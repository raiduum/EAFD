"""Bounded interruption regressions: tiny CPU fixtures, no weights/downloads."""
import argparse
import contextlib
import datetime
import io
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_eafd as eafd
from test_data import Fixture


def validation_args():
    return argparse.Namespace(thresholds=[.5] * 4, tile_size=32, tile_stride=16,
                              val_batch_size=1, resolved_precision='fp32', val_log_every=0)


def sample(index=0):
    return (str(index), np.full((40, 40, 3), 100, np.uint8),
            np.zeros((4, 40, 40), bool), np.ones((40, 40), bool))


class ConstantModel(torch.nn.Module):
    def __init__(self, stop=None):
        super().__init__()
        self.calls = 0
        self.stop = stop

    def forward(self, inputs):
        self.calls += 1
        if self.stop is not None:
            self.stop[0] = True
        return torch.full((len(inputs), 4, *inputs.shape[-2:]), -1.)


def ddp_validation_worker(rank, rendezvous, mode):
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method='file://' + rendezvous,
                                        rank=rank, world_size=2,
                                        timeout=datetime.timedelta(seconds=20))
    try:
        stopped = [False]
        counts = (3, 1) if mode == 'short_rank_stops' else (3, 0)
        model = ConstantModel(stopped if mode == 'short_rank_stops' and rank == 1 else None)
        callback_calls = [0]

        def callback():
            callback_calls[0] += 1
            # An already empty rank receives a stop after the first image round.
            return stopped[0] or (mode == 'empty_rank_stops' and rank == 1 and callback_calls[0] >= 2)

        result = eafd.evaluate_loader(model, [[sample(i)] for i in range(counts[rank])],
                                      validation_args(), torch.device('cpu'), rank, 2,
                                      stop_requested=callback)
        if mode == 'complete_with_empty_rank':
            assert result['images'] == 3, result
        else:
            assert result is None, result
            if mode == 'short_rank_stops' and rank == 1:
                assert model.calls == 1, model.calls
    finally:
        torch.distributed.destroy_process_group()


class TinyTrainModel(torch.nn.Module):
    signal_on_eval = None
    before_signal = None

    def __init__(self, **unused):
        super().__init__()
        self.encoder = torch.nn.Conv2d(3, 4, 1)
        self.head = torch.nn.Conv2d(4, 4, 1)

    def forward(self, images):
        if not self.training and type(self).signal_on_eval is not None:
            signum = type(self).signal_on_eval
            type(self).signal_on_eval = None
            if type(self).before_signal is not None:
                type(self).before_signal()
            os.kill(os.getpid(), signum)
        return self.head(self.encoder(images))


class InterruptTests(unittest.TestCase):
    def test_local_stop_during_tile_discards_partial_image_and_metrics(self):
        stopped = [False]
        model = ConstantModel(stopped)
        with mock.patch.object(eafd.Metrics, 'summarize', side_effect=AssertionError('partial metrics')):
            result = eafd.evaluate_loader(model, [[sample(0)], [sample(1)]], validation_args(),
                                          torch.device('cpu'), stop_requested=lambda: stopped[0])
        self.assertIsNone(result)
        self.assertEqual(model.calls, 1)  # 40x40 normally requires four 32x32 tiles.

    def test_ddp_uneven_and_empty_validation_ranks_stop_without_hanging(self):
        if not torch.distributed.is_gloo_available():
            self.skipTest('Gloo is unavailable')
        for mode in ('short_rank_stops', 'empty_rank_stops', 'complete_with_empty_rank'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                workers = torch.multiprocessing.spawn(ddp_validation_worker,
                    args=(str(Path(temporary) / 'rendezvous'), mode), nprocs=2, join=False)
                deadline = time.monotonic() + 40
                try:
                    while not workers.join(timeout=1):
                        if time.monotonic() >= deadline:
                            self.fail('Validation interruption collective deadlocked: ' + mode)
                finally:
                    for process in workers.processes:
                        if process.is_alive():
                            process.terminate()
                        process.join(timeout=5)

    def test_signals_save_prevalidation_cursor_and_resume_without_retraining(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(temporary)
            with contextlib.redirect_stdout(io.StringIO()):
                fixture.prepare()
            root = Path(temporary)

            def args(directory, resume=False):
                command = ['train', '--index-dir', str(fixture.index), '--output-dir', str(directory),
                           '--device', 'cpu', '--precision', 'fp32', '--cpu-threads', '1',
                           '--num-workers', '0', '--no-pretrained', '--tile-size', '32',
                           '--tile-stride', '16', '--batch-size', '3', '--grad-accum', '1', '--epochs', '2',
                           '--warmup-epochs', '0', '--save-every-steps', '0', '--log-every', '0',
                           '--val-log-every', '0', '--ram-cache-mb', '1']
                if resume:
                    command += ['--resume', 'latest']
                parsed = eafd.build_parser().parse_args(command)
                eafd.validate_args(parsed)
                return parsed

            # Production commands each start a fresh process; this bounded test
            # runs several commands in-process, where interop threads cannot reset.
            with mock.patch.object(eafd, 'EAFDModel', TinyTrainModel), \
                    mock.patch.object(torch, 'set_num_interop_threads'), \
                    contextlib.redirect_stdout(io.StringIO()):
                eafd.train(args(root / 'full'))
                full = eafd.load_checkpoint(root / 'full/latest.pt')
                cases = [('during', signal.SIGINT), ('during', signal.SIGTERM),
                         ('after_validation', signal.SIGINT), ('after_metric', signal.SIGTERM)]
                for stage, signum in cases:
                    directory = root / (stage + str(signum))
                    expected_cursor = ({'epoch': 1, 'next_batch': 0, 'global_step': 3}
                                       if stage == 'after_metric' else
                                       {'epoch': 0, 'next_batch': 3, 'global_step': 3})

                    def check_before_signal():
                        self.assertEqual(eafd.load_checkpoint(directory / 'latest.pt')['cursor'], expected_cursor)

                    original_evaluate, original_json = eafd.evaluate_loader, eafd.atomic_json

                    def after_validation(*values, **kwargs):
                        result = original_evaluate(*values, **kwargs)
                        os.kill(os.getpid(), signum)
                        return result

                    def after_metric(path, payload):
                        result = original_json(path, payload)
                        if Path(path).name.startswith('validation_epoch_'):
                            os.kill(os.getpid(), signum)
                        return result

                    TinyTrainModel.before_signal = check_before_signal if stage == 'during' else None
                    TinyTrainModel.signal_on_eval = signum if stage == 'during' else None
                    try:
                        with contextlib.ExitStack() as patches:
                            if stage == 'after_validation':
                                patches.enter_context(mock.patch.object(eafd, 'evaluate_loader', after_validation))
                            elif stage == 'after_metric':
                                patches.enter_context(mock.patch.object(eafd, 'atomic_json', after_metric))
                            eafd.train(args(directory))
                    finally:
                        TinyTrainModel.signal_on_eval = None
                        TinyTrainModel.before_signal = None
                    paused = eafd.load_checkpoint(directory / 'latest.pt')
                    self.assertEqual(paused['cursor'], expected_cursor)
                    if stage == 'after_metric':
                        self.assertGreaterEqual(paused['best_score'], 0.)
                        self.assertTrue((directory / 'best.pt').exists())
                        self.assertEqual(len(list(directory.glob('validation_epoch_*.json'))), 1)
                    else:
                        self.assertEqual(paused['best_score'], -1.)
                        self.assertFalse((directory / 'best.pt').exists())
                        self.assertFalse(list(directory.glob('validation_epoch_*.json')))
                    eafd.train(args(directory, resume=True))
                    resumed = eafd.load_checkpoint(directory / 'latest.pt')
                    self.assertEqual(resumed['cursor'], full['cursor'])
                    self.assertEqual(resumed['scheduler'], full['scheduler'])
                    self.assertEqual(resumed['best_score'], full['best_score'])
                    for name, tensor in full['model'].items():
                        torch.testing.assert_close(tensor, resumed['model'][name], rtol=0, atol=0, msg=name)


if __name__ == '__main__':
    unittest.main()
