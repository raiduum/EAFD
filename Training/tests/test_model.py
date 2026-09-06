"""Offline structural/loss tests; never fetch pretrained weights or train a run."""
import importlib.util
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
import timm


SCRIPT = Path(__file__).resolve().parents[1] / "train_eafd.py"
SPEC = importlib.util.spec_from_file_location("train_eafd_model_test", SCRIPT)
eafd = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = eafd
SPEC.loader.exec_module(eafd)
torch.set_num_threads(1)


def atto(**kwargs):
    options = dict(encoder_name="convnextv2_atto.fcmae_ft_in1k", pretrained=False,
                   decoder_channels=(32, 24, 16, 12, 8), drop_path=0)
    options.update(kwargs)
    return eafd.EAFDModel(**options)


class ModelTests(unittest.TestCase):
    def test_all_four_complete_base_stages(self):
        model = eafd.EAFDModel(pretrained=False, drop_path=0).eval()
        with torch.no_grad():
            features = model.forward_encoder(torch.rand(1, 3, 64, 96))
            result = model(torch.rand(1, 3, 64, 96))
        self.assertEqual([tuple(x.shape) for x in features],
                         [(1, 128, 16, 24), (1, 256, 8, 12),
                          (1, 512, 4, 6), (1, 1024, 2, 3)])
        self.assertEqual([len(s.blocks) for s in model.encoder.stages], [3, 3, 27, 3])
        self.assertEqual(tuple(result.shape), (1, 4, 64, 96))
        self.assertIsInstance(model.encoder.head, nn.Identity)
        self.assertFalse(any(name.startswith("head.") for name, _ in model.encoder.named_parameters()))

    def test_normalization_is_internal_and_coordinate_preserving(self):
        model = atto().eval()
        observed = []
        hook = model.encoder.stem.register_forward_pre_hook(lambda module, args: observed.append(args[0]))
        rgb = torch.rand(1, 3, 64, 96)
        with torch.no_grad():
            model.forward_encoder(rgb)
        hook.remove()
        torch.testing.assert_close(observed[0], (rgb - model.rgb_mean) / model.rgb_std)
        self.assertEqual(observed[0].shape, rgb.shape)

    def test_learned_detail_and_c_refinement_backward(self):
        model = atto(detail_branch=True, c_refinement=True, gradient_checkpointing=True)
        rgb = torch.rand(2, 3, 64, 64)
        target = torch.zeros(2, 4, 64, 64)
        target[:, 0, 16:48, 31] = 1
        target[:, 1:3, 20:40, 20:40] = 1
        target[:, 3, 30:35, 25:30] = 1
        valid = torch.ones(2, 1, 64, 64)
        result = model(rgb)
        loss = eafd.SegmentationLoss()(result, target, valid)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(stage.grad_checkpointing for stage in model.encoder.stages))
        prefixes = ("encoder.stem.", "encoder.stages.3.", "decoder.",
                    "detail_full.", "detail_half.", "c_refiner.", "factor_head.")
        for prefix in prefixes:
            grads = [p.grad for name, p in model.named_parameters()
                     if name.startswith(prefix) and p.requires_grad]
            self.assertTrue(grads, prefix)
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads), prefix)
            self.assertTrue(any(torch.count_nonzero(g) > 0 for g in grads), prefix)

    def test_output_order_and_c_refinement_changes_only_c(self):
        model = atto(c_refinement=True).eval()
        with torch.no_grad():
            model.factor_head.weight.zero_()
            model.factor_head.bias.copy_(torch.tensor([1., 2., 3., 4.]))
            model.c_refiner[-1].weight.zero_()
            model.c_refiner[-1].bias.fill_(10.)
            result = model(torch.rand(1, 3, 64, 64))
        for index, value in enumerate((11., 2., 3., 4.)):
            torch.testing.assert_close(result[:, index], torch.full_like(result[:, index], value))
        self.assertEqual(eafd.FACTORS, ("C", "F", "G", "D"))

    def test_rejects_silent_resize_and_bad_rgb(self):
        model = atto()
        for rgb in (torch.rand(1, 3, 63, 64), torch.ones(1, 3, 64, 64) * 255,
                    torch.zeros(1, 3, 64, 64, dtype=torch.uint8)):
            with self.assertRaises(ValueError):
                model(rgb)
        with self.assertRaises(ValueError):
            atto(encoder_name="resnet18")

    def test_timm_pretrained_load_is_explicitly_strict(self):
        create = timm.create_model
        observed = []

        def offline_create(name, **kwargs):
            observed.append(dict(kwargs))
            kwargs["pretrained"] = False
            return create(name, **kwargs)

        with patch.object(timm, "create_model", side_effect=offline_create):
            atto(pretrained=True)
        self.assertTrue(observed[0]["pretrained"])
        self.assertTrue(observed[0]["pretrained_strict"])
        self.assertNotIn("features_only", observed[0])

    def test_dense_checkpoint_loading_and_missing_encoder_rejection(self):
        original = atto()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "encoder.pt"
            state = original.encoder.state_dict()
            torch.save({"state_dict": state}, path)
            restored = atto(encoder_checkpoint=str(path))
            for name, value in restored.encoder.state_dict().items():
                torch.testing.assert_close(value, state[name])
            self.assertEqual(restored.encoder_initialization["source"], "local_checkpoint")
            self.assertEqual(len(restored.encoder_initialization["sha256"]), 64)
            broken = dict(state)
            broken.pop("stem.0.weight")
            torch.save(broken, path)
            with self.assertRaises(RuntimeError):
                atto(encoder_checkpoint=str(path))

    def test_official_dense_checkpoint_remapping(self):
        original = atto()
        official = {}
        for name, value in original.encoder.state_dict().items():
            name = name.replace("stem.", "downsample_layers.0.")
            name = re.sub(r"stages\.(\d+)\.downsample\.", r"downsample_layers.\1.", name)
            name = re.sub(r"stages\.(\d+)\.blocks\.(\d+)\.", r"stages.\1.\2.", name)
            name = name.replace("conv_dw", "dwconv").replace("mlp.fc", "pwconv")
            if "mlp.grn." in name:
                name = name.replace("mlp.grn.weight", "grn.gamma").replace("mlp.grn.bias", "grn.beta")
                value = value.reshape(1, 1, 1, -1)
            official[name] = value
        official["head.weight"] = torch.zeros(1000, 320)
        official["head.bias"] = torch.zeros(1000)
        official["norm.weight"] = torch.ones(320)
        official["norm.bias"] = torch.zeros(320)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "official_dense.pt"
            torch.save({"model": official}, path)
            restored = atto(encoder_checkpoint=str(path))
        self.assertEqual(restored.encoder_initialization["format"], "official_dense")
        for name, value in restored.encoder.state_dict().items():
            torch.testing.assert_close(value, original.encoder.state_dict()[name])


class LossTests(unittest.TestCase):
    def test_factorwise_weighted_bce_matches_manual_calculation(self):
        logits = torch.tensor([[[[0., 1.]], [[2., 3.]], [[4., 5.]], [[6., 7.]]]])
        target = torch.tensor([[[[1., 0.]], [[1., 1.]], [[0., 1.]], [[0., 0.]]]])
        valid = torch.ones(1, 1, 1, 2)
        factors = torch.tensor([4., 3., 2., 1.])
        positives = torch.tensor([2., 3., 4., 5.]).view(1, 4, 1, 1)
        expected = F.binary_cross_entropy_with_logits(logits, target, pos_weight=positives,
                                                       reduction="none").mean((0, 2, 3))
        expected = (expected * factors).sum() / factors.sum()
        criterion = eafd.SegmentationLoss(dice_weight=0, factor_weights=factors.tolist(),
                                           pos_weights=positives.flatten().tolist())
        torch.testing.assert_close(criterion(logits, target, valid), expected)

    def test_negative_targets_still_have_bce_and_nonzero_gradients(self):
        logits = torch.zeros(2, 4, 3, 3, requires_grad=True)
        target = torch.zeros_like(logits)
        loss = eafd.SegmentationLoss()(logits, target, torch.ones(2, 1, 3, 3))
        self.assertGreater(float(loss.detach()), 0)
        loss.backward()
        self.assertTrue((logits.grad > 0).all())

    def test_invalid_pixels_do_not_change_loss_or_gradient(self):
        logits = torch.randn(1, 4, 2, 2, requires_grad=True)
        target = torch.zeros_like(logits)
        valid = torch.tensor([[[[1, 0], [0, 0]]]])
        expected = eafd.SegmentationLoss()(logits, target, valid)
        changed = logits.detach().clone()
        changed[:, :, 0, 1] = float("nan")
        changed[:, :, 1, :] = float("inf")
        changed.requires_grad_()
        target[:, :, 1, :] = float("nan")
        actual = eafd.SegmentationLoss()(changed, target, valid)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(changed.grad).all())
        self.assertEqual(int(torch.count_nonzero(changed.grad[:, :, 1, :])), 0)
        self.assertEqual(int(torch.count_nonzero(changed.grad[:, :, 0, 1])), 0)

    def test_all_invalid_is_finite_differentiable_zero(self):
        logits = torch.full((1, 4, 2, 2), float("nan"), requires_grad=True)
        target = torch.full_like(logits, float("nan"))
        loss = eafd.SegmentationLoss()(logits, target, torch.zeros(1, 1, 2, 2))
        self.assertEqual(float(loss.detach()), 0.)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_factor_specific_validity_and_weights_preserve_c_order(self):
        logits = torch.zeros(1, 4, 2, 2, requires_grad=True)
        target = torch.zeros_like(logits)
        target[:, 0] = 1
        criterion = eafd.SegmentationLoss(factor_weights=(1, 0, 0, 0))
        criterion(logits, target, torch.ones_like(logits)).backward()
        self.assertTrue((logits.grad[:, 0] < 0).all())
        self.assertEqual(int(torch.count_nonzero(logits.grad[:, 1:])), 0)


if __name__ == "__main__":
    unittest.main()
