"""Bounded two-rank CPU integration: unequal validation shards and exact resume."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_eafd as eafd
from test_data import Fixture


@unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(),
                     'Two-rank CPU test requires the PyTorch Gloo backend')
class DistributedIntegrationTests(unittest.TestCase):
    def test_two_rank_training_validation_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = Fixture(root)
            fixture.prepare()
            common = [sys.executable, str(Path(eafd.__file__)), 'train',
                      '--index-dir', str(fixture.index), '--device', 'cpu',
                      '--precision', 'fp32', '--cpu-threads', '1', '--num-workers', '0',
                      '--encoder', 'convnextv2_atto', '--no-pretrained',
                      '--decoder-channels', '16', '16', '16', '16', '16',
                      '--tile-size', '32', '--tile-stride', '16', '--batch-size', '2',
                      '--grad-accum', '2', '--epochs', '1', '--warmup-epochs', '0',
                      '--drop-path', '.1', '--log-every', '1', '--val-log-every', '1',
                      '--save-every-steps', '0', '--ram-cache-mb', '1']

            def run(*extra):
                # Launch the same env:// rank contract as torchrun without
                # depending on optional elastic-launcher packages in test hosts.
                with socket.socket() as address:
                    address.bind(('127.0.0.1', 0))
                    port = str(address.getsockname()[1])
                processes, outputs = [], []
                try:
                    for rank in range(2):
                        environment = dict(os.environ, OMP_NUM_THREADS='1', WORLD_SIZE='2',
                                           RANK=str(rank), LOCAL_RANK=str(rank),
                                           MASTER_ADDR='127.0.0.1', MASTER_PORT=port)
                        processes.append(subprocess.Popen(common + list(extra), text=True,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         env=environment))
                    for process in processes:
                        outputs.append(process.communicate(timeout=180)[0])
                    for process in processes:
                        self.assertEqual(process.returncode, 0, '\n'.join(outputs))
                finally:
                    for process in processes:
                        if process.poll() is None:
                            process.kill()
                            process.communicate(timeout=10)

            run('--output-dir', str(root / 'continuous'))
            run('--output-dir', str(root / 'resumed'), '--max-steps', '1')
            partial = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(partial['cursor'], {'epoch': 0, 'next_batch': 2, 'global_step': 1})
            self.assertEqual(len(partial['rng_by_rank']), 2)
            run('--output-dir', str(root / 'resumed'), '--resume', 'latest')
            continuous = eafd.load_checkpoint(root / 'continuous/latest.pt')
            resumed = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(resumed['cursor'], {'epoch': 1, 'next_batch': 0, 'global_step': 2})
            self.assertEqual(continuous['cursor'], resumed['cursor'])
            self.assertEqual(continuous['scheduler'], resumed['scheduler'])
            self.assertEqual(continuous['best_score'], resumed['best_score'])
            for name in continuous['model']:
                torch.testing.assert_close(continuous['model'][name], resumed['model'][name],
                                           rtol=0, atol=0, msg=name)
            metrics = json.loads((root / 'resumed/validation_epoch_0001.json').read_text())
            self.assertEqual(metrics['images'], 3)  # Two images on rank 0, one on rank 1.


if __name__ == '__main__':
    unittest.main()
