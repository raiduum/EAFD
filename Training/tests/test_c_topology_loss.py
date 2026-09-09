"""CPU-only checks of the optional C auxiliary; no images or labels are edited."""
import importlib.util
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F


SCRIPT = Path(__file__).resolve().parents[1] / "train_eafd.py"
SPEC = importlib.util.spec_from_file_location("train_eafd_c_topology_test", SCRIPT)
eafd = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = eafd
SPEC.loader.exec_module(eafd)
torch.set_num_threads(1)


def legacy_loss(logits, target, valid, *, bce_weight=1., dice_weight=1.,
                factor_weights=(1., 1., 1., 1.), pos_weights=(1., 1., 1., 1.), smooth=1.):
    """Frozen pre-auxiliary expression, including its order of operations."""
    keep = valid.bool().expand_as(logits)
    prediction = torch.where(keep, logits.float(), 0.)
    truth = torch.where(keep, target.float(), 0.)
    weight = keep.float()
    axes = (0, 2, 3)
    counts = weight.sum(dim=axes)
    bce = F.binary_cross_entropy_with_logits(
        prediction, truth, reduction="none",
        pos_weight=torch.tensor(pos_weights).view(1, 4, 1, 1))
    per_factor_bce = (bce * weight).sum(dim=axes) / counts.clamp_min(1)
    probability = prediction.sigmoid() * weight
    intersection = (probability * truth).sum(dim=axes)
    denominator = probability.sum(dim=axes) + truth.sum(dim=axes)
    per_factor_dice = 1 - (2 * intersection + smooth) / (denominator + smooth)
    active_weights = torch.tensor(factor_weights) * (counts > 0)
    per_factor = bce_weight * per_factor_bce + dice_weight * per_factor_dice
    return (per_factor * active_weights).sum() / active_weights.sum().clamp_min(1e-12)


class CTopologyTests(unittest.TestCase):
    def sample(self, batch=2):
        generator = torch.Generator().manual_seed(174)
        logits = torch.randn(batch, 4, 17, 19, generator=generator)
        target = torch.zeros_like(logits)
        target[:, 0, 8, 3:16] = 1
        target[:, 1:3, 4:12, 4:12] = 1
        target[:, 3, 5:9, 5:9] = 1
        valid = torch.ones(batch, 1, 17, 19)
        return logits, target, valid

    def test_disabled_auxiliary_is_bitwise_legacy_compatible(self):
        logits, target, valid = self.sample()
        valid[:, :, :3] = 0
        options = dict(bce_weight=.7, dice_weight=1.3, factor_weights=(2., 3., 4., 1.),
                       pos_weights=(2., 1., 1., 3.))
        original = logits.clone().requires_grad_()
        changed = logits.clone().requires_grad_()
        expected = legacy_loss(original, target, valid, **options)
        actual = eafd.SegmentationLoss(c_topology_weight=0., **options)(changed, target, valid)
        self.assertTrue(torch.equal(expected, actual))
        expected.backward()
        actual.backward()
        self.assertTrue(torch.equal(original.grad, changed.grad))

    def test_negative_c_images_keep_bce_and_get_no_auxiliary(self):
        logits, target, valid = self.sample()
        logits.zero_()
        target[:, 0].zero_()
        logits.requires_grad_()
        baseline = eafd.SegmentationLoss()(logits, target, valid)
        actual = eafd.SegmentationLoss(c_topology_weight=.4)(logits, target, valid)
        self.assertTrue(torch.equal(baseline, actual))
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad[:, 0] > 0).all())

    def test_all_invalid_is_differentiable_zero(self):
        logits = torch.full((2, 4, 9, 11), float("nan"), requires_grad=True)
        target = torch.full_like(logits, float("nan"))
        valid = torch.zeros(2, 1, 9, 11)
        loss = eafd.SegmentationLoss(c_topology_weight=.2)(logits, target, valid)
        self.assertEqual(float(loss.detach()), 0.)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_invalid_values_and_roi_padding_cannot_affect_loss(self):
        logits, target, valid = self.sample(batch=1)
        expected = eafd.SegmentationLoss(c_topology_weight=.3)(logits, target, valid)
        padded = F.pad(logits, (4, 3, 2, 5), value=float("nan")).requires_grad_()
        padded_target = F.pad(target, (4, 3, 2, 5), value=float("inf"))
        padded_valid = F.pad(valid, (4, 3, 2, 5))
        actual = eafd.SegmentationLoss(c_topology_weight=.3)(padded, padded_target, padded_valid)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        actual.backward()
        self.assertTrue(torch.isfinite(padded.grad).all())
        self.assertEqual(int(torch.count_nonzero(padded.grad * (1 - padded_valid))), 0)

    def test_roi_hole_masks_nonfinite_values_and_gradients(self):
        logits, target, valid = self.sample(batch=1)
        valid[:, :, 6:11, 8:11] = 0
        criterion = eafd.SegmentationLoss(c_topology_weight=.2)
        expected = criterion(logits, target, valid)
        corrupted = logits.clone()
        corrupted[:, :, 6:11, 8:11] = float("nan")
        corrupted.requires_grad_()
        target[:, :, 6:11, 8:11] = float("nan")
        actual = criterion(corrupted, target, valid)
        self.assertTrue(torch.equal(actual, expected))
        actual.backward()
        self.assertTrue(torch.isfinite(corrupted.grad).all())
        self.assertEqual(int(torch.count_nonzero(corrupted.grad[:, :, 6:11, 8:11])), 0)

    def test_auxiliary_changes_c_gradients_only(self):
        logits, target, valid = self.sample()
        baseline_logits = logits.clone().requires_grad_()
        auxiliary_logits = logits.clone().requires_grad_()
        baseline = eafd.SegmentationLoss()(baseline_logits, target, valid)
        combined = eafd.SegmentationLoss(c_topology_weight=.2)(auxiliary_logits, target, valid)
        baseline.backward()
        combined.backward()
        self.assertTrue(torch.isfinite(auxiliary_logits.grad).all())
        self.assertTrue(torch.equal(baseline_logits.grad[:, 1:], auxiliary_logits.grad[:, 1:]))
        self.assertFalse(torch.equal(baseline_logits.grad[:, 0], auxiliary_logits.grad[:, 0]))

    def test_perfect_crack_beats_missing_segment_and_false_bridge(self):
        target = torch.zeros(1, 1, 17, 19)
        target[:, :, 8, 3:16] = 1
        valid = torch.ones_like(target, dtype=torch.bool)
        perfect = eafd._c_topology_loss(target, target, valid, 10)
        broken = target.clone()
        broken[:, :, 8, 8:11] = 0
        missing = eafd._c_topology_loss(broken, target, valid, 10)
        invented_bridge = eafd._c_topology_loss(target, broken, valid, 10)
        self.assertEqual(float(perfect), 0.)
        self.assertGreater(float(missing), .05)
        self.assertGreater(float(invented_bridge), .05)

    def test_sparse_logits_have_finite_nonzero_gradient_at_missing_crack(self):
        target = torch.zeros(1, 1, 17, 19)
        target[:, :, 8, 3:16] = 1
        probability = .02 + target * .95
        probability[:, :, 8, 8:11] = .1
        logits = torch.logit(probability).requires_grad_()
        loss = eafd._c_topology_loss(logits.sigmoid(), target, torch.ones_like(target), 10)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad[:, :, 8, 8:11] < 0).all())

    def test_skeleton_and_loss_do_not_mutate_or_thicken_targets(self):
        logits, target, valid = self.sample(batch=1)
        before = target.clone()
        skeleton = eafd._soft_c_skeleton(target[:, :1], valid, 10)
        self.assertTrue((skeleton <= target[:, :1]).all())
        eafd.SegmentationLoss(c_topology_weight=.4)(logits, target, valid)
        self.assertTrue(torch.equal(target, before))

    def test_empty_images_do_not_dilute_positive_topology_term(self):
        _, target, valid = self.sample(batch=1)
        probability = torch.full_like(target[:, :1], .2)
        positive = eafd._c_topology_loss(probability, target[:, :1], valid, 10)
        mixed = eafd._c_topology_loss(torch.cat((probability, probability)),
                                     torch.cat((target[:, :1], torch.zeros_like(target[:, :1]))),
                                     torch.cat((valid, valid)), 10)
        self.assertTrue(torch.equal(positive, mixed))

    def test_no_skeleton_in_constant_full_roi_keeps_base_loss(self):
        logits = torch.zeros(1, 4, 17, 19, requires_grad=True)
        target = torch.ones_like(logits)
        valid = torch.ones(1, 1, 17, 19)
        baseline = eafd.SegmentationLoss()(logits, target, valid)
        actual = eafd.SegmentationLoss(c_topology_weight=.2)(logits, target, valid)
        self.assertTrue(torch.equal(actual, baseline))
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_factor_specific_c_validity_is_respected(self):
        logits, target, _ = self.sample()
        valid = torch.ones_like(logits)
        valid[:, 0] = 0
        expected = eafd.SegmentationLoss()(logits, target, valid)
        actual = eafd.SegmentationLoss(c_topology_weight=.3)(logits, target, valid)
        self.assertTrue(torch.equal(actual, expected))

    def test_loss_remains_float32_under_cpu_autocast(self):
        logits, target, valid = self.sample()
        logits = logits.to(torch.bfloat16).requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = eafd.SegmentationLoss(c_topology_weight=.2)(logits, target, valid)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_constructor_rejects_invalid_auxiliary_settings(self):
        for weight in (-.1, float("nan"), float("inf")):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                eafd.SegmentationLoss(c_topology_weight=weight)
        for iterations in (0, -1, 65, True, 1.5):
            with self.subTest(iterations=iterations), self.assertRaises(ValueError):
                eafd.SegmentationLoss(c_skeleton_iterations=iterations)


if __name__ == "__main__":
    unittest.main()
