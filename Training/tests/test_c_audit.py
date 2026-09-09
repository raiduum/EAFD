"""Small offline audits; never modify source labels or require downloaded weights."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_eafd as eafd
from test_data import Fixture


class CAuditGeometryTests(unittest.TestCase):
    def test_size_rank_sampling_is_deterministic_and_bounded(self):
        records = [{'id': f'fixture_{i}', 'factor_pixel_counts': {'C': i}}
                   for i in range(21)]
        first = eafd.audit_c_select_records(records, samples=5, negative_samples=1, seed=12)
        second = eafd.audit_c_select_records(list(reversed(records)), 5, 1, 12)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertEqual(len({v['record']['id'] for v in first}), 6)
        for i, selected in enumerate(first[:5]):
            self.assertIn(selected['selection']['rank'], range(i * 4, (i + 1) * 4))
        self.assertEqual(first[-1]['selection']['stratum'], 'C-absent_random')
        for counts in ((0, 0), (-1, 2), (257, 0)):
            with self.assertRaises(ValueError):
                eafd.audit_c_select_records(records, *counts)

    def test_one_pixel_width_proxy_and_source_array_immutability(self):
        mask = np.zeros((15, 15), bool)
        mask[3:12, 6] = True
        before = mask.copy()
        result = eafd.audit_c_geometry(mask)
        np.testing.assert_array_equal(mask, before)
        self.assertEqual(result['area_per_skeleton_pixel_width_approx_px'], 1)
        self.assertEqual(result['centerline_2edt_minus1_width_approx_px']['p50'], 1)
        self.assertEqual(result['foreground_removed_by_3x3_erosion_fraction'], 1)
        self.assertEqual(result['components_8connected'], 1)
        thick = np.zeros_like(mask)
        thick[3:12, 5:8] = True
        thicker = eafd.audit_c_geometry(thick)
        self.assertGreater(thicker['area_per_skeleton_pixel_width_approx_px'], 1)
        self.assertLess(thicker['foreground_removed_by_3x3_erosion_fraction'], 1)
        empty = eafd.audit_c_geometry(np.zeros_like(mask))
        self.assertEqual(empty['foreground_pixels'], 0)
        self.assertIsNone(empty['area_per_skeleton_pixel_width_approx_px'])

    def test_strict_metrics_remain_separate_from_symmetric_tolerance(self):
        target = np.zeros((15, 15), bool)
        target[3:12, 6] = True
        roi = np.ones_like(target)
        shifted = np.roll(target, 1, axis=1)
        result = eafd.audit_c_pair_metrics(shifted, target, roi)
        self.assertEqual(result['strict']['iou'], 0)
        self.assertEqual(result['strict']['dice'], 0)
        self.assertEqual(result['tolerance_diagnostic_only']['radii']['1']['f1'], 1)
        self.assertEqual(result['skeleton_diagnostic_only']['cldice'], 0)
        shifted = np.roll(target, 2, axis=1)
        result = eafd.audit_c_pair_metrics(shifted, target, roi)
        self.assertEqual(result['tolerance_diagnostic_only']['radii']['1']['f1'], 0)
        self.assertEqual(result['tolerance_diagnostic_only']['radii']['2']['f1'], 1)
        perfect = eafd.audit_c_pair_metrics(target, target, roi)
        self.assertEqual(perfect['strict']['iou'], 1)
        self.assertEqual(perfect['skeleton_diagnostic_only']['cldice'], 1)

    def test_empty_negative_and_roi_metric_conventions(self):
        empty = np.zeros((12, 12), bool)
        roi = np.ones_like(empty)
        metrics = eafd.audit_c_pair_metrics(empty, empty, roi)
        self.assertIsNone(metrics['strict']['dice'])
        self.assertIsNone(metrics['skeleton_diagnostic_only']['cldice'])
        self.assertFalse(metrics['strict']['negative_target_has_false_positive'])
        prediction = empty.copy()
        prediction[4, 4] = True
        metrics = eafd.audit_c_pair_metrics(prediction, empty, roi)
        self.assertTrue(metrics['strict']['negative_target_has_false_positive'])
        self.assertEqual(metrics['tolerance_diagnostic_only']['radii']['2']['precision'], 0)
        self.assertEqual(metrics['skeleton_diagnostic_only']['cldice'], 0)
        roi[4, 4] = False
        self.assertEqual(eafd.audit_c_pair_metrics(prediction, empty, roi)['strict']['prediction_pixels'], 0)


class CAuditOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.fixture = Fixture(self.root)
        self.fixture.prepare()

    def tearDown(self):
        self.temporary.cleanup()

    def args(self, *extra):
        parser = argparse.ArgumentParser()
        eafd.add_audit_c_parser(parser.add_subparsers(dest='command', required=True))
        return parser.parse_args(['audit-c', '--index-dir', str(self.fixture.index),
                                  '--output-dir', str(self.root / 'audit'),
                                  '--samples', '2', '--negative-samples', '1', *extra])

    def hashes(self):
        return {str(path): eafd.file_sha256(path) for folder in
                (self.fixture.data, self.fixture.rois, self.fixture.index)
                for path in folder.rglob('*') if path.is_file()}

    def test_source_only_audit_has_gallery_provenance_and_immutable_inputs(self):
        before = self.hashes()
        args = self.args()
        self.assertEqual(args.device, 'cpu')
        self.assertEqual(args.cache_mode, 'none')
        eafd.audit_c(args)
        self.assertEqual(before, self.hashes())
        report = json.loads((args.output_dir / 'report.json').read_text())
        self.assertTrue(report['source_integrity']['unchanged'])
        self.assertEqual(report['source_integrity']['sha256_before'], report['source_integrity']['sha256_after'])
        self.assertFalse(report['sampling']['representative_of_dataset_prevalence'])
        self.assertEqual(len(report['samples']), 3)
        self.assertTrue((args.output_dir / 'index.html').is_file())
        for sample in report['samples']:
            self.assertTrue((args.output_dir / sample['gallery']).is_file())
            self.assertIn('donor_ids', sample)
            self.assertIn('source_sha256_before', sample)
        saved_report_hash = eafd.file_sha256(args.output_dir / 'report.json')
        with self.assertRaisesRegex(ValueError, 'new or empty'):
            eafd.audit_c(args)
        self.assertEqual(saved_report_hash, eafd.file_sha256(args.output_dir / 'report.json'))

    def test_output_inside_source_or_index_and_disk_cache_are_rejected(self):
        for parent in (self.fixture.data, self.fixture.index):
            args = self.args('--output-dir', str(parent / 'audit'))
            with self.assertRaisesRegex(ValueError, 'outside'):
                eafd.audit_c(args)
            self.assertFalse(args.output_dir.exists())
        with self.assertRaisesRegex(ValueError, 'none/ram'):
            eafd.audit_c(self.args('--cache-mode', 'disk', '--cache-dir', str(self.root / 'cache')))
        self.assertFalse((self.root / 'cache').exists())

    def test_optional_checkpoint_reports_strict_tolerance_and_sweep_separately(self):
        checkpoint = self.root / 'fixture.pt'
        checkpoint.write_bytes(b'trusted test placeholder; loader is mocked')
        args = self.args('--checkpoint', str(checkpoint), '--c-thresholds', '.3', '.7')
        args.resolved_precision = 'fp32'
        def probabilities(model, rgb, *unused):
            return np.full((4, *rgb.shape[:2]), .5, dtype=np.float32)
        before = self.hashes()
        with mock.patch.object(eafd, 'setup_runtime', return_value=(torch.device('cpu'), 0, 1)), \
             mock.patch.object(eafd, 'checkpoint_model', return_value=(torch.nn.Identity(), {'cursor': {'epoch': 1}})), \
             mock.patch.object(eafd, 'predict_probabilities', side_effect=probabilities):
            eafd.audit_c(args)
        report = json.loads((args.output_dir / 'report.json').read_text())
        self.assertEqual(before, self.hashes())
        self.assertEqual(report['checkpoint_sha256'], eafd.file_sha256(checkpoint))
        sample = report['samples'][0]
        self.assertEqual(set(sample['strict_factors']), {'C', 'F', 'G', 'D', 'EAFD'})
        self.assertEqual(set(sample['C_threshold_sweep']), {'0.3', '0.7'})
        self.assertIn('strict', sample['C_at_primary_threshold'])
        self.assertIn('tolerance_diagnostic_only', sample['C_at_primary_threshold'])
        self.assertIn('skeleton_diagnostic_only', sample['C_at_primary_threshold'])


if __name__ == '__main__':
    unittest.main()
