"""Offline runtime and end-to-end resume checks. No downloaded weights/data."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_eafd as eafd
from test_data import Fixture


class Pointwise(torch.nn.Module):
    def forward(self, images):
        return torch.cat((images[:, :1], images[:, 1:2], images[:, 2:3], images[:, :1]), dim=1) * 4 - 2


class RunnerTests(unittest.TestCase):
    def test_sampler_cursor_epoch_rank_and_tail(self):
        sampler = eafd.EpochSampler(9, 2, 42, epoch=3)
        full = list(sampler)
        self.assertEqual(len(full), 9)
        self.assertEqual(sampler.batches, 5)
        resumed = eafd.EpochSampler(9, 2, 42, epoch=3, start_batch=2)
        self.assertEqual(list(resumed), full[4:])
        self.assertEqual(len(resumed), 5)
        self.assertNotEqual(full, list(eafd.EpochSampler(9, 2, 42, epoch=4)))
        ranks = [list(eafd.EpochSampler(9, 2, 42, epoch=3, rank=r, world_size=2)) for r in range(2)]
        self.assertEqual(list(map(len, ranks)), [5, 5])
        self.assertEqual(len(set(ranks[0]) | set(ranks[1])), 9)
        self.assertEqual(len(set(ranks[0]) & set(ranks[1])), 1)

    def test_native_overlap_reconstruction_and_subtile_padding(self):
        model = Pointwise()
        for shape in ((57, 91), (12, 10), (64, 64)):
            rgb = np.random.default_rng(2).integers(0, 256, (*shape, 3), dtype=np.uint8)
            actual = eafd.predict_probabilities(model, rgb, 32, 17, 3, torch.device('cpu'))
            tensor = torch.tensor(rgb.transpose(2, 0, 1)[None], dtype=torch.float32) / 255
            expected = model(tensor).sigmoid().numpy()[0]
            np.testing.assert_allclose(actual, expected, atol=1e-7)
            self.assertEqual(actual.shape, (4, *shape))
        with self.assertRaises(ValueError):
            eafd.tile_positions(1024, 512, 513)

    def test_metrics_empty_labels_overlap_and_subset_diagnostic(self):
        target = np.zeros((4, 10, 12), bool)
        roi = np.ones((10, 12), bool)
        target[1, 3:6, 3:6] = True
        target[2, 4:8, 4:8] = True
        metric = eafd.Metrics()
        metric.update(target, target, roi)
        metric.update(np.zeros_like(target), np.zeros_like(target), roi)
        summary = metric.summarize()
        self.assertEqual(summary['images'], 2)
        self.assertEqual(summary['selection_score'], 1)
        self.assertEqual(summary['negative_image_false_positive_rate'], 0)
        self.assertEqual(summary['factors']['C']['positive_images'], 0)
        self.assertEqual(summary['fg_exclusive_pixel_accuracy'], 1)
        prediction = target.copy()
        prediction[3, 0, 0] = True
        metric.update(prediction, target, roi)
        self.assertEqual(metric.summarize()['raw_D_outside_F_pixels'], 1)

    def test_parser_hyperparameter_validation(self):
        base = ['train', '--index-dir', '/unused', '--output-dir', '/unused']
        for extra in (['--lr', 'nan'], ['--tile-stride', '600'], ['--epochs', '0'],
                      ['--factor-weights', '0', '0', '0', '0'], ['--cache-mode', 'disk']):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                eafd.validate_args(eafd.build_parser().parse_args(base + extra))

    def test_signature_protects_validation_definition_but_not_stop_cap(self):
        args = eafd.build_parser().parse_args(['train', '--index-dir', '/unused', '--output-dir', '/unused'])
        args.resolved_precision = 'fp32'
        config, metadata = eafd.model_config(args), {'fingerprint': 'fixed'}
        baseline = eafd.training_signature(args, metadata, config, 1, torch.device('cpu'))
        for key, value in [('limit_val', 3), ('thresholds', [.6] * 4), ('tile_stride', 128), ('val_every', 2)]:
            changed = copy.deepcopy(args)
            setattr(changed, key, value)
            self.assertNotEqual(baseline, eafd.training_signature(changed, metadata, config, 1, torch.device('cpu')))
        args.max_steps = 1
        args.num_workers = 0
        self.assertEqual(baseline, eafd.training_signature(args, metadata, config, 1, torch.device('cpu')))


class TrainingIntegrationTests(unittest.TestCase):
    def run_command(self, command):
        result = subprocess.run([sys.executable, str(eafd.Path(eafd.__file__)), *command],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout)
        return result.stdout

    def test_train_pause_resume_exact_with_workers_and_short_accumulation_tail(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(temporary)
            fixture.prepare()
            root = Path(temporary)
            common = ['train', '--index-dir', str(fixture.index), '--device', 'cpu',
                      '--precision', 'fp32', '--cpu-threads', '1', '--num-workers', '2',
                      '--encoder', 'convnextv2_atto', '--no-pretrained',
                      '--decoder-channels', '16', '16', '16', '16', '16',
                      '--tile-size', '32', '--tile-stride', '16', '--batch-size', '2',
                      '--grad-accum', '2', '--epochs', '2', '--warmup-epochs', '0',
                      '--drop-path', '.1', '--log-every', '1', '--save-every-steps', '0',
                      '--ram-cache-mb', '1']
            self.run_command(common + ['--output-dir', str(root / 'continuous')])
            self.run_command(common + ['--output-dir', str(root / 'resumed'), '--max-steps', '2'])
            partial = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(partial['cursor'], {'epoch': 0, 'next_batch': 4, 'global_step': 2})
            output = self.run_command(common + ['--output-dir', str(root / 'resumed'), '--max-steps', '2', '--resume', 'latest'])
            self.assertIn('already reached', output)
            self.run_command(common + ['--output-dir', str(root / 'resumed'), '--resume', 'latest'])
            full = eafd.load_checkpoint(root / 'continuous/latest.pt')
            resumed = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(full['cursor'], {'epoch': 2, 'next_batch': 0, 'global_step': 6})
            self.assertEqual(full['cursor'], resumed['cursor'])
            self.assertEqual(full['scheduler'], resumed['scheduler'])
            self.assertEqual(full['best_score'], resumed['best_score'])
            for name in full['model']:
                torch.testing.assert_close(full['model'][name], resumed['model'][name], rtol=0, atol=0, msg=name)
            self.run_command(['evaluate', '--index-dir', str(fixture.index), '--checkpoint', str(root / 'resumed/best.pt'),
                              '--device', 'cpu', '--num-workers', '0', '--cpu-threads', '1',
                              '--tile-size', '32', '--tile-stride', '16', '--output', str(root / 'metrics.json')])
            self.assertEqual(json.loads((root / 'metrics.json').read_text())['images'], 3)
            row = fixture.rows[1]
            self.run_command(['predict', '--checkpoint', str(root / 'resumed/best.pt'),
                              '--input', str(fixture.data / row['image_path']),
                              '--roi', str(fixture.rois / (row['synthetic_id'] + '_ROI.png')),
                              '--output-dir', str(root / 'predictions'), '--device', 'cpu', '--cpu-threads', '1',
                              '--tile-size', '32', '--tile-stride', '16'])
            masks = [np.array(eafd.Image.open(root / 'predictions/raw_masks' / (row['synthetic_id'] + '_' + f + '.png'))) == 0
                     for f in (*eafd.FACTORS, 'EAFD')]
            np.testing.assert_array_equal(masks[-1], np.logical_or.reduce(masks[:4]))
            self.assertFalse(np.any(np.logical_or.reduce(masks[:4]) & ~fixture.roi))


if __name__ == '__main__':
    unittest.main()
