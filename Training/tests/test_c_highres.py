"""Offline independent C path, immutable labels/base weights, and restart contracts."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_eafd as eafd
from test_data import Fixture, digest

torch.set_num_threads(1)


def tiny(**kwargs):
    config = dict(encoder_name='convnextv2_atto', pretrained=False,
                  decoder_channels=[16] * 5, drop_path=.3,
                  c_highres_channels=(4, 8, 16), c_context_channels=4)
    config.update(kwargs)
    return eafd.EAFDModel(**config)


def arguments(*extra):
    return eafd.build_parser().parse_args([
        'train', '--index-dir', '/unused', '--output-dir', '/unused', *extra])


def write_baseline(path, fingerprint):
    """A complete tiny model checkpoint; warm starts do not consume optimizer/RNG state."""
    torch.manual_seed(213)
    model = tiny().eval()
    payload = {'schema': eafd.CHECKPOINT_SCHEMA, 'model': model.state_dict(),
               'model_config': model.model_config, 'dataset_fingerprint': fingerprint,
               'signature': 'offline-highres-baseline',
               'cursor': {'epoch': 0, 'next_batch': 0, 'global_step': 0}}
    eafd.atomic_checkpoint(path, payload)
    return payload


def assert_nested_exact(test_case, expected, actual, path='state'):
    """Compare complete optimizer/scaler containers, not just checkpoint metadata."""
    test_case.assertIs(type(actual), type(expected), path)
    if isinstance(expected, torch.Tensor):
        test_case.assertEqual(expected.dtype, actual.dtype, path)
        test_case.assertEqual(expected.shape, actual.shape, path)
        test_case.assertTrue(torch.equal(expected, actual), path)
    elif isinstance(expected, np.ndarray):
        test_case.assertEqual(expected.dtype, actual.dtype, path)
        np.testing.assert_array_equal(expected, actual, err_msg=path)
    elif isinstance(expected, dict):
        test_case.assertEqual(set(expected), set(actual), path)
        for key, value in expected.items():
            assert_nested_exact(test_case, value, actual[key], f'{path}.{key}')
    elif isinstance(expected, (list, tuple)):
        test_case.assertEqual(len(expected), len(actual), path)
        for index, (left, right) in enumerate(zip(expected, actual)):
            assert_nested_exact(test_case, left, right, f'{path}[{index}]')
    else:
        test_case.assertEqual(expected, actual, path)


class CHighResolutionTests(unittest.TestCase):
    def test_frozen_base_fgd_bitwise_and_all_new_parameters_receive_gradients(self):
        torch.manual_seed(612)
        baseline = tiny().eval()
        original = {name: value.clone() for name, value in baseline.state_dict().items()}
        model = tiny(c_highres=True, gradient_checkpointing=True)
        result = eafd.load_initial_weights(model, {'model': original}, allow_new_c_highres=True)
        self.assertTrue(result['new_independent_c_highres'])
        self.assertFalse(result['c_prediction_inherited'])
        model.set_c_only_training()
        image = torch.rand(2, 3, 32, 64)
        image_before = image.clone()
        with torch.no_grad():
            expected = baseline(image)
            actual = model(image)
        self.assertEqual(tuple(actual.shape), (2, 4, 32, 64))
        torch.testing.assert_close(actual[:, 1:], expected[:, 1:], rtol=0, atol=0)
        self.assertFalse(torch.equal(actual[:, 0], expected[:, 0]))
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith('c_highres_branch.'), name)
        target = torch.zeros_like(actual)
        target[:, 0, 5:27, 23] = 1
        before_target = target.clone()
        criterion = eafd.SegmentationLoss(factor_weights=(1, 0, 0, 0), c_topology_weight=.1)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.005)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(image), target, torch.ones(2, 1, 32, 64))
            loss.backward()
            for name, parameter in model.named_parameters():
                if name.startswith('c_highres_branch.'):
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    if step == 0:
                        self.assertGreater(int(torch.count_nonzero(parameter.grad)), 0, name)
                else:
                    self.assertIsNone(parameter.grad, name)
            optimizer.step()
        for mode in (False, True, False, True):
            model.train(mode)
            self.assertFalse(model.encoder.training)
            self.assertEqual(model.c_highres_branch.training, mode)
            with torch.no_grad():
                output = model(image)
            torch.testing.assert_close(output[:, 1:], expected[:, 1:], rtol=0, atol=0)
        for name, value in original.items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0, msg=name)
        torch.testing.assert_close(image, image_before, rtol=0, atol=0)
        torch.testing.assert_close(target, before_target, rtol=0, atol=0)

    def test_checkpointing_on_off_same_loss_and_gradients_with_detached_inputs(self):
        torch.manual_seed(491)
        plain = tiny(c_highres=True, gradient_checkpointing=False, drop_path=0)
        checkpointed = tiny(c_highres=True, gradient_checkpointing=True, drop_path=0)
        checkpointed.load_state_dict(plain.state_dict(), strict=True)
        image = torch.rand(2, 3, 32, 64)
        self.assertFalse(image.requires_grad)
        target = torch.zeros(2, 4, 32, 64)
        target[0, 0, 4:28, 19] = 1
        target[1, 0, 17, 6:54] = 1
        valid = torch.ones(2, 1, 32, 64)
        criterion = eafd.SegmentationLoss(factor_weights=(1, 0, 0, 0), c_topology_weight=.1)
        outputs, losses, gradient_states = [], [], []
        for model in (plain, checkpointed):
            model.set_c_only_training()
            observed = []
            hooks = [model.c_highres_branch.rgb_full.register_forward_pre_hook(
                lambda module, inputs: observed.append(inputs[0].requires_grad))]
            hooks.extend(projection.register_forward_pre_hook(
                lambda module, inputs: observed.append(inputs[0].requires_grad))
                for projection in model.c_highres_branch.context_projections)
            prediction = model(image)
            loss = criterion(prediction, target, valid)
            loss.backward()
            for hook in hooks:
                hook.remove()
            self.assertGreaterEqual(len(observed), 5)
            self.assertFalse(any(observed))
            outputs.append(prediction.detach())
            losses.append(loss.detach())
            gradients = {}
            for name, parameter in model.named_parameters():
                if name.startswith('c_highres_branch.'):
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(int(torch.count_nonzero(parameter.grad)), 0, name)
                    gradients[name] = parameter.grad.clone()
                else:
                    self.assertIsNone(parameter.grad, name)
            gradient_states.append(gradients)
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
        assert_nested_exact(self, gradient_states[0], gradient_states[1], 'highres_gradients')

    def test_independent_c_order_and_native_rgb_all_stage_context_paths(self):
        model = tiny(c_highres=True).eval()
        branch = model.c_highres_branch
        rgb_shapes, context_shapes = {}, {}
        hooks = []
        for name in ('rgb_full', 'rgb_half', 'rgb_quarter'):
            hooks.append(getattr(branch, name).register_forward_hook(
                lambda module, args, output, key=name: rgb_shapes.__setitem__(key, tuple(output.shape[-2:]))))
        for index, projection in enumerate(branch.context_projections):
            hooks.append(projection.register_forward_pre_hook(
                lambda module, args, key=index: context_shapes.__setitem__(key, tuple(args[0].shape[-2:]))))
        with torch.no_grad():
            rgb = torch.rand(1, 3, 64, 96)
            model(rgb)
        for hook in hooks:
            hook.remove()
        self.assertEqual(rgb_shapes, {'rgb_full': (64, 96), 'rgb_half': (32, 48), 'rgb_quarter': (16, 24)})
        self.assertEqual(context_shapes, {0: (16, 24), 1: (8, 12), 2: (4, 6), 3: (2, 3)})
        # C is an independent head, not baseline C plus a residual.
        with torch.no_grad():
            model.factor_head.weight.zero_()
            model.factor_head.bias.copy_(torch.tensor([-9., 2., 3., 4.]))
            branch.head.weight.zero_()
            branch.head.bias.fill_(7.)
            result = model(rgb)
        self.assertEqual(eafd.FACTORS, ('C', 'F', 'G', 'D'))
        for channel, expected in enumerate((7., 2., 3., 4.)):
            torch.testing.assert_close(result[:, channel], torch.full_like(result[:, channel], expected))

    def test_new_rgb_path_is_nonconstant_and_prior_initialization_is_explicit(self):
        torch.manual_seed(99)
        model = tiny(c_highres=True, c_initial_probability=.02).eval()
        branch = model.c_highres_branch
        torch.testing.assert_close(branch.head.bias,
                                   torch.full_like(branch.head.bias, math.log(.02 / .98)))
        self.assertGreater(int(torch.count_nonzero(branch.head.weight)), 0)
        rgb = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            features = model.forward_encoder(rgb)
            actual = branch(rgb, features)
            changed_rgb = branch(1 - rgb, features)
            changed_context = branch(rgb, [torch.zeros_like(feature) for feature in features])
        self.assertFalse(torch.equal(actual, changed_rgb))
        self.assertFalse(torch.equal(actual, changed_context))
        self.assertGreater(float(actual.std()), 0)

    def test_invalid_configuration_and_mode_combinations(self):
        for options in ({'c_refinement': True}, {'c_highres_channels': (0, 8, 16)},
                        {'c_highres_channels': (4, 8)}, {'c_context_channels': 0},
                        {'c_initial_probability': 0}, {'c_initial_probability': 1},
                        {'c_initial_probability': float('nan')}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tiny(c_highres=True, **options)
        with self.assertRaises(ValueError):
            tiny().set_c_only_training()
        model = tiny(c_highres=True)
        model.set_c_only_training()
        model.set_c_only_training(False)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))
        self.assertTrue(model.encoder.training)

    def test_initial_weights_allow_only_the_entire_new_branch(self):
        baseline = tiny()
        model = tiny(c_highres=True)
        checkpoint = {'model': baseline.state_dict(), 'model_config': baseline.model_config}
        with self.assertRaisesRegex(ValueError, 'CONTRACT_MISMATCH'):
            eafd.load_initial_weights(model, checkpoint)
        self.assertTrue(eafd.load_initial_weights(model, checkpoint, allow_new_c_highres=True)['new_independent_c_highres'])
        branch_keys = [name for name in model.state_dict() if name.startswith('c_highres_branch.')]
        for mode in ('missing_base', 'wrong_shape', 'unexpected', 'partial_branch', 'existing_missing_branch'):
            broken = {'model': dict(checkpoint['model']), 'model_config': dict(checkpoint['model_config'])}
            if mode == 'missing_base':
                broken['model'].pop('factor_head.bias')
            elif mode == 'wrong_shape':
                broken['model']['factor_head.bias'] = torch.zeros(3)
            elif mode == 'unexpected':
                broken['model']['unexpected.weight'] = torch.zeros(1)
            elif mode == 'partial_branch':
                broken['model'][branch_keys[0]] = model.state_dict()[branch_keys[0]]
            else:
                broken['model_config']['c_highres'] = True
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'CONTRACT_MISMATCH'):
                eafd.load_initial_weights(model, broken, allow_new_c_highres=True)
        existing = {'model': copy.deepcopy(model.state_dict()), 'model_config': model.model_config}
        self.assertFalse(eafd.load_initial_weights(model, existing, allow_new_c_highres=True)['new_independent_c_highres'])
        existing['model'].pop(branch_keys[-1])
        with self.assertRaisesRegex(ValueError, 'CONTRACT_MISMATCH'):
            eafd.load_initial_weights(model, existing, allow_new_c_highres=True)
        residual = tiny(c_refinement=True)
        with self.assertRaises(ValueError):
            eafd.load_initial_weights(model, {'model': residual.state_dict(), 'model_config': residual.model_config},
                                      allow_new_c_highres=True)

    def test_fresh_config_inherits_base_and_locks_existing_highres_options(self):
        legacy_config = dict(tiny().model_config)
        for name in ('c_highres', 'c_highres_channels', 'c_context_channels', 'c_initial_probability'):
            legacy_config.pop(name, None)
        checkpoint = {'model_config': legacy_config}
        args = arguments('--train-mode', 'c-highres', '--init-from', '/trusted/base.pt',
                         '--c-highres-channels', '4', '8', '16', '--c-context-channels', '4',
                         '--c-initial-probability', '.02', '--gradient-checkpointing')
        config = eafd.inherit_checkpoint_config(args, checkpoint)
        self.assertTrue(config['c_highres'])
        self.assertFalse(config['c_refinement'])
        self.assertTrue(config['gradient_checkpointing'])
        self.assertEqual(list(config['c_highres_channels']), [4, 8, 16])
        self.assertEqual(config['c_initial_probability'], .02)
        self.assertEqual(config['encoder_name'], legacy_config['encoder_name'])
        for extra in (['--c-highres-channels', '8', '8', '16'], ['--c-context-channels', '8'],
                      ['--c-initial-probability', '.03'], ['--no-gradient-checkpointing']):
            existing_args = arguments('--train-mode', 'c-highres', '--init-from', '/trusted/highres.pt', *extra)
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'ARCHITECTURE_CONFLICT'):
                eafd.inherit_checkpoint_config(existing_args, {'model_config': config})
        with self.assertRaisesRegex(ValueError, 'BASELINE_WITHOUT_C_REFINEMENT'):
            eafd.inherit_checkpoint_config(arguments('--train-mode', 'c-highres', '--init-from', '/trusted/refine.pt'),
                                           {'model_config': tiny(c_refinement=True).model_config})

    def test_cli_invalid_values_and_signature_protects_new_architecture(self):
        for extra in (['--train-mode', 'c-highres'], ['--c-highres', '--c-refinement'],
                      ['--c-highres-channels', '0', '8', '16'], ['--c-context-channels', '0'],
                      ['--c-initial-probability', '1'], ['--c-initial-probability', 'nan']):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                eafd.validate_args(arguments(*extra))
        args = arguments('--c-highres')
        args.resolved_precision = 'fp32'
        meta = {'fingerprint': 'same'}
        initial = eafd.training_signature(args, meta, eafd.model_config(args), 1, torch.device('cpu'))
        for name, value in (('c_highres_channels', [4, 8, 16]), ('c_context_channels', 4),
                            ('c_initial_probability', .02), ('c_highres', False)):
            changed = copy.deepcopy(args)
            setattr(changed, name, value)
            signature = eafd.training_signature(changed, meta, eafd.model_config(changed), 1, torch.device('cpu'))
            self.assertNotEqual(initial, signature, name)

    def test_checkpoint_reload_produces_identical_predictions(self):
        model = tiny(c_highres=True).eval()
        image = torch.rand(1, 3, 32, 64)
        with torch.no_grad():
            expected = model(image)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            eafd.atomic_checkpoint(path, {'schema': eafd.CHECKPOINT_SCHEMA,
                'model': model.state_dict(), 'model_config': model.model_config})
            restored, _ = eafd.checkpoint_model(type('Args', (), {'checkpoint': path})(), torch.device('cpu'))
            with torch.no_grad():
                actual = restored(image)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_native_thin_labels_and_rgb_are_not_resized_or_mutated(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(directory)
            records, meta = fixture.prepare()
            record = next(r for r in records if r['combo'] == 'C')
            paths = list(fixture.data.rglob('*.png')) + list(fixture.index.rglob('*.png'))
            hashes = {str(path): digest(path) for path in paths}
            store = eafd.SampleStore(meta['data_dir'], cache_mode='none')
            rgb, target, roi = store.load(record)
            tile = eafd.TileDataset([record], store, tile_size=32, augment=False)[0]
            np.testing.assert_array_equal(tile['target'][:, :16, :20].numpy(), target)
            np.testing.assert_allclose(tile['image'][:, :16, :20].numpy(), rgb.transpose(2, 0, 1) / 255., atol=1e-7)
            self.assertEqual(int(tile['target'][0].sum()), 8)
            self.assertEqual(int(tile['target'][:, 16:, :].sum()), 0)
            self.assertEqual(int(tile['valid'][:, 16:, :].sum()), 0)
            model = tiny(c_highres=True)
            model.set_c_only_training()
            loss = eafd.SegmentationLoss(factor_weights=(1, 0, 0, 0))(
                model(tile['image'][None]), tile['target'][None], tile['valid'][None])
            loss.backward()
            self.assertEqual(hashes, {str(path): digest(path) for path in paths})

    def test_bounded_toy_thin_line_overfit_with_negative_image(self):
        # A computational sanity check, NOT evidence of real EAFD performance.
        torch.manual_seed(713)
        model = tiny(c_highres=True, drop_path=0)
        model.set_c_only_training()
        target = torch.zeros(3, 4, 32, 32)
        target[0, 0, 4:28, 10] = 1
        target[1, 0, 16, 4:28] = 1
        rgb = torch.full((3, 3, 32, 32), .8)
        rgb -= target[:, :1] * .7
        original_rgb, original_target = rgb.clone(), target.clone()
        with torch.no_grad():
            context = model.forward_encoder(rgb)
        branch = model.c_highres_branch
        optimizer = torch.optim.Adam(branch.parameters(), lr=.01)
        criterion = eafd.SegmentationLoss(factor_weights=(1, 0, 0, 0), pos_weights=(10, 1, 1, 1))
        valid = torch.ones(3, 1, 32, 32)
        losses = []
        for _ in range(80):
            optimizer.zero_grad(set_to_none=True)
            c_logits = branch(rgb, context)
            logits = torch.cat((c_logits, torch.zeros(3, 3, 32, 32)), 1)
            loss = criterion(logits, target, valid)
            losses.append(float(loss.detach()))
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            prediction = branch(rgb, context).sigmoid() >= .5
        truth = target[:, :1].bool()
        iou = float((prediction & truth).sum() / (prediction | truth).sum())
        self.assertLess(losses[-1], losses[0] * .7)
        self.assertGreater(iou, .5)
        self.assertLessEqual(int(prediction[2].sum()), 4)
        torch.testing.assert_close(rgb, original_rgb, rtol=0, atol=0)
        torch.testing.assert_close(target, original_target, rtol=0, atol=0)


class CHighResolutionIntegrationTests(unittest.TestCase):
    def run_command(self, command, succeeds=True):
        result = subprocess.run([sys.executable, eafd.__file__, *command],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        self.assertEqual(result.returncode == 0, succeeds, result.stdout)
        return result.stdout

    def test_single_process_exact_resume_preserves_sources_and_base(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = Fixture(root)
            _, metadata = fixture.prepare()
            path = root / 'baseline.pt'
            baseline = write_baseline(path, metadata['fingerprint'])
            source_hash = digest(path)
            common = ['train', '--index-dir', str(fixture.index), '--device', 'cpu', '--precision', 'fp32',
                      '--cpu-threads', '1', '--num-workers', '0', '--tile-size', '32', '--tile-stride', '16',
                      '--batch-size', '2', '--grad-accum', '2', '--epochs', '2', '--warmup-epochs', '0',
                      '--log-every', '1', '--save-every-steps', '0', '--cache-mode', 'none',
                      '--train-mode', 'c-highres', '--c-highres-channels', '4', '8', '16',
                      '--c-context-channels', '4', '--c-topology-weight', '.1', '--gradient-checkpointing']
            self.run_command(common + ['--output-dir', str(root / 'full'), '--init-from', str(path)])
            output = self.run_command(common + ['--output-dir', str(root / 'resumed'),
                                      '--init-from', str(path), '--max-steps', '1'])
            self.assertIn('"new_independent_c_highres": true', output)
            partial = eafd.load_checkpoint(root / 'resumed/latest.pt')
            self.assertEqual(partial['cursor'], {'epoch': 0, 'next_batch': 2, 'global_step': 1})
            self.assertEqual(partial['args']['factor_weights'], [1, 0, 0, 0])
            self.assertEqual(partial['args']['selection_metric'], 'c-iou')
            self.assertEqual(len(partial['optimizer']['param_groups']), 1)
            self.run_command(common + ['--output-dir', str(root / 'resumed'), '--resume', 'latest'])
            full, resumed = (eafd.load_checkpoint(root / run / 'latest.pt') for run in ('full', 'resumed'))
            self.assertEqual(full['cursor'], resumed['cursor'])
            self.assertEqual(full['scheduler'], resumed['scheduler'])
            self.assertEqual(full['best_score'], resumed['best_score'])
            self.assertTrue(full['optimizer']['state'])
            assert_nested_exact(self, full['optimizer'], resumed['optimizer'], 'optimizer')
            # CPU fp32 intentionally disables GradScaler, so its saved state is
            # empty; still verify the complete state instead of silently skipping it.
            assert_nested_exact(self, full['scaler'], resumed['scaler'], 'scaler')
            for name, value in full['model'].items():
                torch.testing.assert_close(value, resumed['model'][name], rtol=0, atol=0, msg=name)
                if not name.startswith('c_highres_branch.'):
                    torch.testing.assert_close(value, baseline['model'][name], rtol=0, atol=0, msg=name)
            self.assertEqual(digest(path), source_hash)
            validation = json.loads((root / 'full/validation_epoch_0002.json').read_text())
            self.assertEqual(validation['selection_score'], validation['factors']['C']['iou'])
            output = self.run_command(common + ['--output-dir', str(root / 'resumed'), '--resume', 'latest',
                                      '--c-context-channels', '8'], succeeds=False)
            self.assertIn('ARCHITECTURE_CONFLICT', output)


if __name__ == '__main__':
    unittest.main()
