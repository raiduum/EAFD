"""C-only warm starts, frozen F/G/D, provenance and exact continuation."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_eafd as eafd
from test_data import Fixture, digest

torch.set_num_threads(1)


def tiny(**kwargs):
    config = dict(encoder_name='convnextv2_atto', pretrained=False,
                  decoder_channels=[16] * 5, drop_path=.3)
    config.update(kwargs)
    return eafd.EAFDModel(**config)


def arguments(*extra):
    return eafd.build_parser().parse_args([
        'train', '--index-dir', '/unused', '--output-dir', '/unused', *extra])


class CRefinementTests(unittest.TestCase):
    def test_initial_prediction_and_frozen_fgd_after_update_and_mode_switches(self):
        baseline = tiny().eval()
        source = {k: v.clone() for k, v in baseline.state_dict().items()}
        model = tiny(c_refinement=True)
        result = eafd.load_initial_weights(model, {'model': source}, True)
        self.assertTrue(result['new_zero_initialized_c_refiner'])
        model.set_c_only_training()
        rgb = torch.rand(2, 3, 32, 64)
        with torch.no_grad():
            before = baseline(rgb)
            torch.testing.assert_close(model(rgb), before, rtol=0, atol=0)
        self.assertTrue(model.c_refiner.training)
        self.assertFalse(model.encoder.training)
        for name, param in model.named_parameters():
            self.assertEqual(param.requires_grad, name.startswith('c_refiner.'))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        target = torch.zeros_like(before)
        target[:, 0, 5:25, 18] = 1
        criterion = eafd.SegmentationLoss(factor_weights=(1, 0, 0, 0), c_topology_weight=.1)
        for _ in range(2):
            optimizer.zero_grad()
            loss = criterion(model(rgb), target, torch.ones(2, 1, 32, 64))
            loss.backward()
            optimizer.step()
        for mode in (False, True):
            module = model.train(mode)
            self.assertFalse(module.encoder.training)
            with torch.no_grad():
                after = module(rgb)
            torch.testing.assert_close(after[:, 1:], before[:, 1:], rtol=0, atol=0)
            self.assertFalse(torch.equal(after[:, 0], before[:, 0]))
        for name, tensor in source.items():
            torch.testing.assert_close(model.state_dict()[name], tensor, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if not n.startswith('c_refiner.')))

    def test_partial_or_incompatible_initial_weights_fail(self):
        model = tiny(c_refinement=True)
        source = tiny().state_dict()
        with self.assertRaisesRegex(ValueError, 'CONTRACT_MISMATCH'):
            eafd.load_initial_weights(model, {'model': source})
        with self.assertRaisesRegex(ValueError, 'CONTRACT_MISMATCH'):
            eafd.load_initial_weights(model, {'model': source, 'model_config': {'c_refinement': True}}, True)
        for mode in ('missing_base', 'wrong_shape', 'unexpected', 'partial_refiner'):
            broken = dict(source)
            if mode == 'missing_base':
                broken.pop('factor_head.bias')
            elif mode == 'wrong_shape':
                broken['factor_head.bias'] = torch.zeros(3)
            elif mode == 'unexpected':
                broken['junk'] = torch.zeros(1)
            else:
                broken['c_refiner.1.bias'] = model.state_dict()['c_refiner.1.bias']
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'CONTRACT_MISMATCH'):
                eafd.load_initial_weights(model, {'model': broken}, True)
        complete = copy.deepcopy(model.state_dict())
        self.assertFalse(eafd.load_initial_weights(model, {'model': complete}, True)['new_zero_initialized_c_refiner'])

    def test_freeze_requires_refiner_and_can_be_disabled(self):
        with self.assertRaises(ValueError):
            tiny().set_c_only_training()
        model = tiny(c_refinement=True)
        model.set_c_only_training()
        model.set_c_only_training(False)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertTrue(model.encoder.training)

    def test_architecture_is_inherited_with_only_new_c_residual_allowed(self):
        checkpoint = {'model_config': tiny().model_config}
        args = arguments('--train-mode', 'c-refine', '--init-from', '/trusted/best.pt')
        config = eafd.inherit_checkpoint_config(args, checkpoint)
        self.assertEqual(config['encoder_name'], 'convnextv2_atto')
        self.assertEqual(list(config['decoder_channels']), [16] * 5)
        self.assertFalse(config['pretrained'])
        self.assertTrue(config['c_refinement'])
        self.assertFalse(config['detail_branch'])
        for extra in (['--detail-branch'], ['--encoder', 'convnextv2_base'],
                      ['--no-c-refinement'], ['--pretrained'], ['--drop-path', '.1']):
            args = arguments('--train-mode', 'c-refine', '--init-from', '/trusted/best.pt', *extra)
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'ARCHITECTURE_CONFLICT'):
                eafd.inherit_checkpoint_config(args, checkpoint)

    def test_legacy_provenance_requires_matching_run_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'best.pt'
            checkpoint = {'signature': 'source-signature'}
            with self.assertRaisesRegex(ValueError, 'PROVENANCE_MISSING'):
                eafd.checkpoint_dataset_fingerprint(checkpoint, path)
            eafd.atomic_json(path.parent / 'run.json', {'signature': 'wrong', 'dataset': {'fingerprint': 'same'}})
            with self.assertRaises(ValueError):
                eafd.checkpoint_dataset_fingerprint(checkpoint, path)
            eafd.atomic_json(path.parent / 'run.json', {'signature': 'source-signature', 'dataset': {'fingerprint': 'same'}})
            self.assertEqual(eafd.checkpoint_dataset_fingerprint(checkpoint, path), 'same')
            checkpoint['dataset_fingerprint'] = 'modern'
            self.assertEqual(eafd.checkpoint_dataset_fingerprint(checkpoint, path), 'modern')

    def test_checkpoint_digest_is_bound_to_loaded_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.pt'
            eafd.atomic_checkpoint(path, {'schema': eafd.CHECKPOINT_SCHEMA, 'model': {'a': torch.ones(1)}})
            loaded, sha256 = eafd.load_checkpoint(path, with_hash=True)
            self.assertEqual(sha256, digest(path))
            torch.testing.assert_close(loaded['model']['a'], torch.ones(1))

    def test_c_selection_keeps_exact_metrics_and_requires_positive_targets(self):
        validation = {'selection_score': .9, 'factors': {'C': {'iou': .28, 'positive_images': 1}}}
        self.assertEqual(eafd.select_validation_score(validation, 'c-iou'), .28)
        self.assertEqual(validation['factors']['C']['iou'], .28)
        self.assertEqual(validation['macro_positive_image_factor_dice'], .9)
        validation['factors']['C']['positive_images'] = 0
        with self.assertRaises(ValueError):
            eafd.select_validation_score(validation, 'c-iou')

    def test_signature_protects_new_experiment_definition(self):
        args = arguments()
        args.resolved_precision = 'fp32'
        meta, config = {'fingerprint': 'same'}, eafd.model_config(args)
        before = eafd.training_signature(args, meta, config, 1, torch.device('cpu'))
        for key, value in [('train_mode', 'c-refine'), ('c_topology_weight', .1),
                           ('c_skeleton_iterations', 15), ('selection_metric', 'c-iou'),
                           ('initialization', {'sha256': 'different-source'})]:
            changed = copy.deepcopy(args)
            setattr(changed, key, value)
            with self.subTest(key=key):
                self.assertNotEqual(before, eafd.training_signature(changed, meta, config, 1, torch.device('cpu')))

    def test_invalid_c_training_arguments(self):
        for extra in (['--train-mode', 'c-refine'], ['--c-topology-weight', '-1'],
                      ['--c-topology-weight', 'nan'], ['--c-skeleton-iterations', '0'],
                      ['--c-skeleton-iterations', '65'],
                      ['--init-from', '/a', '--encoder-checkpoint', '/b']):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                eafd.validate_args(arguments(*extra))


class CRefinementIntegrationTests(unittest.TestCase):
    def run_command(self, command, succeeds=True):
        result = subprocess.run([sys.executable, eafd.__file__, *command],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=180)
        if succeeds:
            self.assertEqual(result.returncode, 0, result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        return result.stdout

    def test_baseline_warm_start_and_refiner_resume_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            fixture.prepare()
            common = ['train', '--index-dir', str(fixture.index), '--device', 'cpu', '--precision', 'fp32',
                      '--cpu-threads', '1', '--num-workers', '0', '--tile-size', '32', '--tile-stride', '16',
                      '--batch-size', '2', '--grad-accum', '2', '--epochs', '2', '--warmup-epochs', '0',
                      '--log-every', '1', '--save-every-steps', '0', '--cache-mode', 'none']
            self.run_command(common + ['--output-dir', str(root / 'baseline'), '--encoder', 'convnextv2_atto',
                                      '--no-pretrained', '--decoder-channels', *(['16'] * 5)])
            source_path = root / 'baseline/best.pt'
            source = eafd.load_checkpoint(source_path)
            source_hash = digest(source_path)
            specific = ['--train-mode', 'c-refine', '--c-topology-weight', '.1', '--crop-c-probability', '.5']
            self.run_command(common + specific + ['--output-dir', str(root / 'full'), '--init-from', str(source_path)])
            output = self.run_command(common + specific + ['--output-dir', str(root / 'resumed'),
                                      '--init-from', str(source_path), '--max-steps', '1'])
            self.assertIn('"new_zero_initialized_c_refiner": true', output)
            partial = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(partial['cursor'], {'epoch': 0, 'next_batch': 2, 'global_step': 1})
            self.assertEqual(partial['args']['factor_weights'], [1, 0, 0, 0])
            self.assertEqual(partial['args']['selection_metric'], 'c-iou')
            self.assertEqual(len(partial['optimizer']['param_groups']), 1)
            self.assertEqual(partial['model_config']['encoder_name'], 'convnextv2_atto')
            self.run_command(common + specific + ['--output-dir', str(root / 'resumed'), '--resume', 'latest'])
            full, resumed = (eafd.load_checkpoint(root / run / 'latest.pt') for run in ('full', 'resumed'))
            self.assertEqual(full['cursor'], resumed['cursor'])
            self.assertEqual(full['scheduler'], resumed['scheduler'])
            self.assertEqual(full['best_score'], resumed['best_score'])
            for name, value in full['model'].items():
                torch.testing.assert_close(value, resumed['model'][name], rtol=0, atol=0, msg=name)
                if not name.startswith('c_refiner.'):
                    torch.testing.assert_close(value, source['model'][name], rtol=0, atol=0, msg=name)
            self.assertEqual(digest(source_path), source_hash)
            val = json.loads((root / 'full/validation_epoch_0002.json').read_text())
            self.assertEqual(val['selection_score'], val['factors']['C']['iou'])
            rejected = self.run_command(common + specific + ['--output-dir', str(root / 'resumed'),
                       '--resume', 'latest', '--c-topology-weight', '.2'], succeeds=False)
            self.assertIn('RESUME_CONTRACT_MISMATCH', rejected)
            wrong = dict(source, dataset_fingerprint='different-split')
            eafd.atomic_checkpoint(root / 'wrong.pt', wrong)
            rejected = self.run_command(common + specific + ['--output-dir', str(root / 'wrong-run'),
                       '--init-from', str(root / 'wrong.pt')], succeeds=False)
            self.assertIn('INITIAL_DATASET_SPLIT_MISMATCH', rejected)
            self.assertFalse((root / 'wrong-run').exists())


if __name__ == '__main__':
    unittest.main()
