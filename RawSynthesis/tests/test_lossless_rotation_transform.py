from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from eafd_raw_synthesis.compositor import (
    BatchCompositor,
    _centered_canvas_axis_placement,
    _lossless_rotation_canvas_size,
)
from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.constants import FACTORS
from eafd_raw_synthesis.recipe import PlacementRecipe, SampleRecipe

try:
    import torch
    import torch.nn.functional as torch_functional
except ImportError:  # pragma: no cover
    torch = None
    torch_functional = None


class _ArrayAssetStore:
    def __init__(
        self,
        semantic: np.ndarray,
        *,
        alpha: np.ndarray | None = None,
        luminance: np.ndarray | None = None,
        chroma: np.ndarray | None = None,
        specimen_domain: np.ndarray | None = None,
    ) -> None:
        semantic = np.asarray(semantic, dtype=np.uint8)
        size = int(semantic.shape[-1])
        self.semantic = semantic
        self.alpha = np.asarray(
            np.ones((1, size, size), dtype=np.float32)
            if alpha is None
            else alpha,
            dtype=np.float32,
        )
        self.luminance = np.asarray(
            np.arange(size * size, dtype=np.float32).reshape(1, size, size)
            / max(1, size * size - 1)
            if luminance is None
            else luminance,
            dtype=np.float32,
        )
        self.chroma = np.asarray(
            np.repeat(self.luminance, 3, axis=0)
            if chroma is None
            else chroma,
            dtype=np.float32,
        )
        self.specimen_domain = np.asarray(
            np.ones((1, size, size), dtype=np.uint8)
            if specimen_domain is None
            else specimen_domain,
            dtype=np.uint8,
        )

    def batch(self, asset_ids: list[str], device: object):
        count = len(asset_ids)

        def repeated(value: np.ndarray):
            return torch.from_numpy(
                np.repeat(value[None], count, axis=0)
            ).to(device=device)

        return (
            repeated(self.luminance),
            repeated(self.chroma),
            repeated(self.alpha),
            repeated(self.semantic),
            repeated(self.specimen_domain),
        )


class _NativeCAssetStore(_ArrayAssetStore):
    def __init__(
        self,
        semantic: np.ndarray,
        *,
        native_c: np.ndarray,
        content_box: tuple[int, int, int, int],
    ) -> None:
        super().__init__(semantic)
        self.native_c = np.asarray(native_c, dtype=np.uint8)
        self.content_box = content_box

    def native_c_geometry_batch(self, asset_ids: list[str]):
        return [(self.native_c, self.content_box) for _ in asset_ids]


class _MappedAssetStore:
    def __init__(
        self,
        payloads: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.payloads = payloads
        self.assets = {}

    def batch(self, asset_ids: list[str], device: object):
        semantics = np.stack(
            [self.payloads[asset_id][0] for asset_id in asset_ids]
        ).astype(np.uint8)
        domains = np.stack(
            [self.payloads[asset_id][1] for asset_id in asset_ids]
        ).astype(np.uint8)
        count, _, size, _ = semantics.shape
        luminance = np.zeros((count, 1, size, size), dtype=np.float32)
        chroma = np.zeros((count, 3, size, size), dtype=np.float32)
        alpha = semantics.any(axis=1, keepdims=True).astype(np.float32)
        return tuple(
            torch.from_numpy(value).to(device=device)
            for value in (luminance, chroma, alpha, semantics, domains)
        )


def _component_count(mask: np.ndarray) -> int:
    remaining = np.asarray(mask, dtype=bool).copy()
    height, width = remaining.shape
    count = 0
    while remaining.any():
        count += 1
        y, x = np.argwhere(remaining)[0]
        remaining[y, x] = False
        stack = [(int(y), int(x))]
        while stack:
            current_y, current_x = stack.pop()
            for delta_y in (-1, 0, 1):
                for delta_x in (-1, 0, 1):
                    if delta_y == 0 and delta_x == 0:
                        continue
                    next_y = current_y + delta_y
                    next_x = current_x + delta_x
                    if (
                        0 <= next_y < height
                        and 0 <= next_x < width
                        and remaining[next_y, next_x]
                    ):
                        remaining[next_y, next_x] = False
                        stack.append((next_y, next_x))
    return count


def _paint_segment(
    mask: np.ndarray,
    start: tuple[int, int],
    stop: tuple[int, int],
    *,
    radius: int,
) -> None:
    steps = max(abs(stop[0] - start[0]), abs(stop[1] - start[1])) + 1
    ys = np.rint(np.linspace(start[0], stop[0], steps)).astype(int)
    xs = np.rint(np.linspace(start[1], stop[1], steps)).astype(int)
    for y, x in zip(ys, xs, strict=True):
        mask[
            max(0, y - radius) : min(mask.shape[0], y + radius + 1),
            max(0, x - radius) : min(mask.shape[1], x + radius + 1),
        ] = 1


@unittest.skipIf(torch is None, "PyTorch is not installed")
class LosslessRotationTransformTests(unittest.TestCase):
    @staticmethod
    def _compositor(
        semantic: np.ndarray,
        *,
        alpha: np.ndarray | None = None,
        luminance: np.ndarray | None = None,
        device: object | None = None,
    ) -> BatchCompositor:
        compositor = BatchCompositor.__new__(BatchCompositor)
        compositor.torch = torch
        compositor.functional = torch_functional
        compositor.asset_store = _ArrayAssetStore(
            semantic,
            alpha=alpha,
            luminance=luminance,
        )
        compositor.config = load_config()
        compositor.device = (
            torch.device("cpu") if device is None else torch.device(device)
        )
        return compositor

    @staticmethod
    def _semantic(size: int) -> np.ndarray:
        return np.zeros((len(FACTORS), size, size), dtype=np.uint8)

    def test_same_parity_diagonal_canvas_size_table(self) -> None:
        expected = {
            1: 5,
            2: 6,
            3: 7,
            4: 8,
            8: 14,
            64: 94,
            512: 728,
        }
        for nominal, padded in expected.items():
            with self.subTest(nominal=nominal):
                self.assertEqual(
                    _lossless_rotation_canvas_size(nominal), padded
                )
                self.assertEqual(padded % 2, nominal % 2)
                self.assertGreaterEqual(
                    padded,
                    math.ceil(math.hypot(nominal, nominal)) + 2,
                )

    def test_centered_canvas_axis_uses_true_even_canvas_center(self) -> None:
        origin, realized, requested = _centered_canvas_axis_placement(
            30.5 / 63.0,
            64,
            94,
        )
        self.assertEqual(origin, -16)
        self.assertEqual(requested, 30.5)
        self.assertEqual(realized, 30.5)

    def test_centered_canvas_axis_reports_unavoidable_half_pixel_error(
        self,
    ) -> None:
        _, realized, requested = _centered_canvas_axis_placement(
            30.0 / 63.0,
            64,
            94,
        )
        self.assertEqual(requested, 30.0)
        self.assertEqual(abs(realized - requested), 0.5)

    def test_centered_canvas_two_axis_parity_error_stays_within_gate(
        self,
    ) -> None:
        canvas_size = _lossless_rotation_canvas_size(512)
        _, realized_x, requested_x = _centered_canvas_axis_placement(
            411.0 / 1023.0,
            1024,
            canvas_size,
        )
        _, realized_y, requested_y = _centered_canvas_axis_placement(
            219.0 / 511.0,
            512,
            canvas_size,
        )
        error = math.hypot(
            realized_x - requested_x,
            realized_y - requested_y,
        )
        self.assertLessEqual(error, math.sqrt(0.5**2 + 0.5**2))
        self.assertLessEqual(error, 0.75)

    def test_zero_degree_preserves_nominal_global_coordinates(self) -> None:
        size = 8
        c_index = FACTORS.index("C")
        semantic = self._semantic(size)
        semantic[c_index, 1:3, 5:7] = 1
        luminance = np.arange(
            size * size, dtype=np.float32
        ).reshape(1, size, size)
        compositor = self._compositor(
            semantic,
            alpha=semantic.any(axis=0, keepdims=True).astype(np.float32),
            luminance=luminance,
        )
        transformed_luminance, _, _, transformed_semantic, _, padded, _ = (
            compositor._rotate_bucket(["asset"], [0.0], size)
        )
        pad = (padded - size) // 2
        np.testing.assert_allclose(
            transformed_luminance[0, :, pad : pad + size, pad : pad + size]
            .cpu()
            .numpy(),
            luminance * semantic.any(axis=0, keepdims=True),
            atol=1e-5,
        )

        center = 18
        global_actual = np.zeros((40, 40), dtype=bool)
        global_expected = np.zeros_like(global_actual)
        padded_start = center - padded // 2
        nominal_start = center - size // 2
        rotated_c = transformed_semantic[0, c_index].cpu().numpy()
        global_actual[
            padded_start : padded_start + padded,
            padded_start : padded_start + padded,
        ] = rotated_c
        global_expected[
            nominal_start : nominal_start + size,
            nominal_start : nominal_start + size,
        ] = semantic[c_index] > 0
        np.testing.assert_array_equal(global_actual, global_expected)

    def test_corner_support_survives_diagonal_rotation_without_canvas_crop(
        self,
    ) -> None:
        size = 16
        c_index = FACTORS.index("C")
        semantic = self._semantic(size)
        semantic[c_index, :3, :3] = 1
        semantic[c_index, :3, -3:] = 1
        semantic[c_index, -3:, :3] = 1
        semantic[c_index, -3:, -3:] = 1
        compositor = self._compositor(semantic)
        _, _, _, transformed_semantic, _, padded, _ = compositor._rotate_bucket(
            ["asset"], [45.0], size
        )
        transformed = transformed_semantic[0, c_index].cpu().numpy()
        self.assertEqual(_component_count(transformed), 4)
        coordinates = np.argwhere(transformed)
        self.assertGreater(int(coordinates[:, 0].min()), 0)
        self.assertLess(int(coordinates[:, 0].max()), padded - 1)
        self.assertGreater(int(coordinates[:, 1].min()), 0)
        self.assertLess(int(coordinates[:, 1].max()), padded - 1)

    def test_connected_c_path_remains_connected_after_rotation(self) -> None:
        size = 32
        c_index = FACTORS.index("C")
        semantic = self._semantic(size)
        for offset in range(5, 27):
            semantic[c_index, offset - 1 : offset + 1, offset] = 1
        semantic[c_index, 15:17, 15:27] = 1
        compositor = self._compositor(semantic)
        _, _, _, transformed_semantic, _, _, _ = compositor._rotate_bucket(
            ["asset"], [31.0], size
        )
        transformed = transformed_semantic[0, c_index].cpu().numpy()
        self.assertTrue(transformed.any())
        self.assertEqual(_component_count(transformed), 1)

    def test_c_factor_patch_rotation_avoids_common_threshold_widening(
        self,
    ) -> None:
        size = 64
        c_index = FACTORS.index("C")
        semantic = self._semantic(size)
        semantic[c_index, 32, 10:54] = 1

        common = self._compositor(semantic)
        factor_patch = self._compositor(semantic)
        factor_patch.asset_store.assets = {
            "asset": SimpleNamespace(
                asset_kind="factor_patch",
                primary_factor="C",
            )
        }
        common_c = common._rotate_bucket(["asset"], [23.0], size)[3][
            0, c_index
        ].cpu().numpy()
        factor_patch_c = factor_patch._rotate_bucket(
            ["asset"], [23.0], size
        )[3][0, c_index].cpu().numpy()

        self.assertTrue(factor_patch_c.any())
        self.assertTrue(np.all(factor_patch_c <= common_c))
        self.assertLess(int(factor_patch_c.sum()), int(common_c.sum()))

    def test_native_c_replaces_only_c_and_avoids_normalized_thickening(
        self,
    ) -> None:
        source_size = 64
        native_size = 256
        roi_size = 160
        c_index = FACTORS.index("C")
        native_c = np.zeros((native_size, native_size), dtype=np.uint8)
        _paint_segment(native_c, (210, 128), (112, 128), radius=2)
        _paint_segment(native_c, (112, 128), (48, 70), radius=2)
        _paint_segment(native_c, (112, 128), (48, 186), radius=2)
        conservative_c = (
            torch_functional.interpolate(
                torch.from_numpy(native_c[None, None]).float(),
                size=(source_size, source_size),
                mode="area",
            )[0, 0]
            > 0.0
        ).numpy()
        semantic = self._semantic(source_size)
        semantic[c_index] = conservative_c
        # Keep C inside an existing surface appearance support so changing the
        # label geometry cannot alter any continuous appearance plane.
        semantic[FACTORS.index("F")] = 1

        normalized = self._compositor(semantic)
        native = self._compositor(semantic)
        native.asset_store = _NativeCAssetStore(
            semantic,
            native_c=native_c,
            content_box=(0, 0, source_size, source_size),
        )
        old_result = normalized._rotate_bucket(["asset"], [23.0], roi_size)
        new_result = native._rotate_bucket(["asset"], [23.0], roi_size)
        old_semantic = old_result[3][0].cpu().numpy()
        new_semantic = new_result[3][0].cpu().numpy()
        old_c = old_semantic[c_index]
        new_c = new_semantic[c_index]

        self.assertTrue(new_c.any())
        self.assertEqual(_component_count(new_c), 1)
        self.assertLess(int(new_c.sum()), 0.80 * int(old_c.sum()))
        padded_old_c = np.pad(old_c.astype(bool), 1, mode="constant")
        one_pixel_support = np.zeros_like(old_c, dtype=bool)
        for offset_y in range(3):
            for offset_x in range(3):
                one_pixel_support |= padded_old_c[
                    offset_y : offset_y + old_c.shape[0],
                    offset_x : offset_x + old_c.shape[1],
                ]
        self.assertTrue(np.all(new_c <= one_pixel_support))
        np.testing.assert_array_equal(new_semantic[1:], old_semantic[1:])
        for index in (0, 1, 2):
            np.testing.assert_allclose(
                new_result[index].cpu().numpy(),
                old_result[index].cpu().numpy(),
                rtol=0.0,
                atol=0.0,
            )

    def test_native_c_non_square_letterbox_preserves_sparse_surface_planes(
        self,
    ) -> None:
        source_size = 64
        native_height = 96
        native_width = 192
        roi_size = 160
        content_box = (4, 18, 60, 46)
        c_index = FACTORS.index("C")
        native_c = np.zeros((native_height, native_width), dtype=np.uint8)
        _paint_segment(native_c, (48, 18), (48, 170), radius=1)
        _paint_segment(native_c, (48, 108), (18, 142), radius=1)
        conservative_c = (
            torch_functional.interpolate(
                torch.from_numpy(native_c[None, None]).float(),
                size=(content_box[3] - content_box[1], content_box[2] - content_box[0]),
                mode="area",
            )[0, 0]
            > 0.0
        ).numpy()
        semantic = self._semantic(source_size)
        semantic[
            c_index,
            content_box[1] : content_box[3],
            content_box[0] : content_box[2],
        ] = conservative_c
        semantic[FACTORS.index("F"), 35:42, 8:28] = 1
        semantic[FACTORS.index("G"), 20:26, 18:27] = 1
        semantic[FACTORS.index("D"), 35:39, 42:48] = 1
        semantic[FACTORS.index("F")] |= semantic[FACTORS.index("D")]

        normalized = self._compositor(semantic)
        native = self._compositor(semantic)
        native.asset_store = _NativeCAssetStore(
            semantic,
            native_c=native_c,
            content_box=content_box,
        )
        old_result = normalized._rotate_bucket(["atlas"], [19.0], roi_size)
        new_result = native._rotate_bucket(["atlas"], [19.0], roi_size)
        old_semantic = old_result[3][0].cpu().numpy()
        new_semantic = new_result[3][0].cpu().numpy()
        new_c = new_semantic[c_index]
        surface_union = new_semantic[1:].any(axis=0)

        self.assertTrue(new_c.any())
        self.assertEqual(_component_count(new_c), 1)
        self.assertLess(int(new_c.sum()), int(old_semantic[c_index].sum()))
        self.assertTrue(bool((new_c & ~surface_union).any()))
        np.testing.assert_array_equal(new_semantic[1:], old_semantic[1:])
        semantic_union = new_semantic.any(axis=0)
        for plane in (new_result[0], new_result[1], new_result[2]):
            values = plane[0].cpu().numpy()
            self.assertTrue(np.all(values[:, ~semantic_union] == 0.0))

        diagnostic = new_result[6][0]
        self.assertTrue(diagnostic["applicable"])
        self.assertTrue(diagnostic["accepted"])
        self.assertFalse(diagnostic["cleared_for_retry"])
        self.assertEqual(
            diagnostic["resulting_pixel_count"], int(new_c.sum())
        )
        self.assertLessEqual(
            diagnostic["outside_support_fraction"],
            diagnostic["maximum_appearance_support_clip_fraction"],
        )

    def test_native_c_support_mismatch_clears_candidate_without_aborting(self) -> None:
        size = 64
        c_index = FACTORS.index("C")
        semantic = self._semantic(size)
        semantic[c_index, 8:14, 8:28] = 1
        semantic[FACTORS.index("F")] = 1
        native_c = np.zeros((size, size), dtype=np.uint8)
        native_c[48:54, 36:56] = 1
        compositor = self._compositor(semantic)
        compositor.asset_store = _NativeCAssetStore(
            semantic,
            native_c=native_c,
            content_box=(0, 0, size, size),
        )

        _, _, _, transformed_semantic, _, _, support = compositor._rotate_bucket(
            ["mismatched-atlas"], [0.0], size
        )

        self.assertFalse(bool(transformed_semantic[0, c_index].any()))
        self.assertTrue(
            bool(transformed_semantic[0, FACTORS.index("F")].any())
        )
        self.assertTrue(support[0]["applicable"])
        self.assertFalse(support[0]["accepted"])
        self.assertTrue(support[0]["cleared_for_retry"])
        self.assertIn(
            "native_c_geometry_support_mismatch",
            support[0]["failure_reasons"],
        )

    def test_downscale_uses_area_support_threshold(self) -> None:
        source_size = 8
        nominal_size = 4
        c_index = FACTORS.index("C")
        semantic = self._semantic(source_size)
        semantic[c_index, 0, 0] = 1
        compositor = self._compositor(semantic)
        _, _, _, transformed_semantic, _, padded, _ = compositor._rotate_bucket(
            ["asset"], [0.0], nominal_size
        )
        pad = (padded - nominal_size) // 2
        nominal = transformed_semantic[
            0,
            c_index,
            pad : pad + nominal_size,
            pad : pad + nominal_size,
        ]
        self.assertTrue(bool(nominal[0, 0]))

    def test_c_factor_patch_downscale_filters_quarter_pixel_coverage(
        self,
    ) -> None:
        source_size = 8
        nominal_size = 4
        c_index = FACTORS.index("C")
        semantic = self._semantic(source_size)
        semantic[c_index, 0, 0] = 1
        semantic[c_index, 2:4, 2] = 1
        compositor = self._compositor(semantic)
        compositor.asset_store.assets = {
            "asset": SimpleNamespace(
                asset_kind="factor_patch",
                primary_factor="C",
            )
        }

        _, _, _, transformed_semantic, _, padded, _ = compositor._rotate_bucket(
            ["asset"], [0.0], nominal_size
        )
        pad = (padded - nominal_size) // 2
        nominal = transformed_semantic[
            0,
            c_index,
            pad : pad + nominal_size,
            pad : pad + nominal_size,
        ]

        self.assertFalse(bool(nominal[0, 0]))
        self.assertTrue(bool(nominal[1, 1]))
        self.assertTrue(bool(nominal.any()))

    @unittest.skipUnless(
        torch is not None
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available(),
        "MPS is not available",
    )
    def test_nondivisible_area_downscale_uses_mps_cpu_fallback(self) -> None:
        source_size = 512
        nominal_size = 384
        c_index = FACTORS.index("C")
        semantic = self._semantic(source_size)
        semantic[c_index, 40:80, 100:180] = 1
        compositor = self._compositor(semantic, device="mps")
        _, _, _, transformed_semantic, _, _, _ = compositor._rotate_bucket(
            ["asset"], [0.0], nominal_size
        )
        transformed = transformed_semantic[0, c_index].cpu().numpy()
        self.assertTrue(transformed.any())

    def test_d_is_contained_by_f_and_alpha_is_semantically_bounded(self) -> None:
        size = 18
        f_index = FACTORS.index("F")
        d_index = FACTORS.index("D")
        semantic = self._semantic(size)
        semantic[d_index, 2:7, 11:16] = 1
        alpha = np.ones((1, size, size), dtype=np.float32)
        compositor = self._compositor(semantic, alpha=alpha)
        _, _, transformed_alpha, transformed_semantic, _, _, _ = (
            compositor._rotate_bucket(["asset"], [23.0], size)
        )
        factors = transformed_semantic[0].cpu().numpy()
        transformed_d = factors[d_index]
        transformed_f = factors[f_index]
        self.assertTrue(transformed_d.any())
        self.assertTrue(np.all(transformed_d <= transformed_f))
        union = factors.any(axis=0)
        transformed_alpha_array = transformed_alpha[0, 0].cpu().numpy()
        self.assertTrue(np.all(transformed_alpha_array[~union] == 0.0))
        self.assertGreater(float(transformed_alpha_array[union].max()), 0.0)

    def test_source_specimen_domain_is_eroded_before_exact_transform(self) -> None:
        size = 12
        semantic = self._semantic(size)
        semantic[FACTORS.index("F"), 4:8, 4:8] = 1
        source_domain = np.ones((1, size, size), dtype=np.uint8)
        compositor = self._compositor(semantic)
        compositor.asset_store = _ArrayAssetStore(
            semantic,
            specimen_domain=source_domain,
        )
        compositor.config = {
            "synthesis": {
                "placement_transform": {
                    "canvas_guard_pixels": 1,
                    "semantic_coverage_threshold": 0.10,
                    "surface_atlas_source_domain_erosion_pixels": 2,
                    "surface_atlas_source_domain_coverage_threshold": 0.999999,
                }
            }
        }
        _, _, _, _, transformed_domain, padded, _ = compositor._rotate_bucket(
            ["atlas"], [0.0], size
        )
        pad = (padded - size) // 2
        nominal = transformed_domain[
            0,
            0,
            pad : pad + size,
            pad : pad + size,
        ].cpu().numpy()
        expected = np.zeros((size, size), dtype=bool)
        expected[2:-2, 2:-2] = True
        np.testing.assert_array_equal(nominal, expected)

    def test_mixed_batch_keeps_surface_domains_in_original_sample_and_slot(
        self,
    ) -> None:
        size = 8
        f_index = FACTORS.index("F")
        c_index = FACTORS.index("C")
        atlas_a = self._semantic(size)
        atlas_a[f_index, 1:7, 1:7] = 1
        atlas_b = self._semantic(size)
        atlas_b[f_index, 2:6, :4] = 1
        local_c = self._semantic(size)
        local_c[c_index, 3:5, 2:6] = 1
        full_domain = np.ones((1, size, size), dtype=np.uint8)
        left_domain = np.zeros_like(full_domain)
        left_domain[:, :, :4] = 1
        no_domain = np.zeros_like(full_domain)
        store = _MappedAssetStore(
            {
                "atlas-a": (atlas_a, full_domain),
                "atlas-b": (atlas_b, left_domain),
                "local-c": (local_c, no_domain),
            }
        )
        config = load_config()
        config["synthesis"]["device"] = "cpu"
        config["synthesis"]["require_cuda"] = False
        config["synthesis"]["placement_transform"][
            "surface_atlas_source_domain_erosion_pixels"
        ] = 0
        compositor = BatchCompositor(
            store,
            config=config,
            device=torch.device("cpu"),
        )

        def placement(
            asset_id: str,
            *,
            kind: str,
            target: str,
            center: float,
            z_order: int,
        ) -> PlacementRecipe:
            return PlacementRecipe(
                asset_id=asset_id,
                donor_sample_id=asset_id,
                semantic_factors=(target,),
                semantic_factor_scores={target: 0.8},
                center_x_fraction=center,
                center_y_fraction=center,
                roi_size=size,
                rotation_degrees=0.0,
                residual_strength=1.0,
                z_order=z_order,
                asset_kind=kind,
                target_factor=target,
            )

        recipes = (
            SampleRecipe(
                synthetic_id="mixed-0",
                synthetic_index=0,
                background_sample_id="background-0",
                synthesis_mode="inject",
                recipe_seed=1,
                attempt=0,
                placements=(
                    placement(
                        "atlas-a",
                        kind="surface_atlas",
                        target="F",
                        center=0.25,
                        z_order=0,
                    ),
                ),
                observation={},
            ),
            SampleRecipe(
                synthetic_id="mixed-1",
                synthetic_index=1,
                background_sample_id="background-1",
                synthesis_mode="inject",
                recipe_seed=2,
                attempt=0,
                placements=(
                    placement(
                        "local-c",
                        kind="factor_patch",
                        target="C",
                        center=0.25,
                        z_order=0,
                    ),
                    placement(
                        "atlas-b",
                        kind="surface_atlas",
                        target="F",
                        center=0.75,
                        z_order=1,
                    ),
                ),
                observation={},
            ),
        )
        output_size = 32
        backgrounds = {
            "sample_ids": ["background-0", "background-1"],
            "rgb": np.full(
                (2, output_size, output_size, 3), 128, dtype=np.uint8
            ),
            "factor_masks": np.zeros(
                (2, len(FACTORS), output_size, output_size), dtype=bool
            ),
            "overall_mask": np.zeros(
                (2, output_size, output_size), dtype=bool
            ),
            "surface_mask": np.ones(
                (2, output_size, output_size), dtype=bool
            ),
            "verified_clean": np.ones((2,), dtype=bool),
            "factor_scores": np.zeros((2, len(FACTORS)), dtype=np.float64),
        }

        outputs = compositor.compose(backgrounds, recipes).cpu_numpy()
        domains = outputs["transformed_source_specimen_domains"]
        present = outputs["transformed_source_specimen_domain_present"]
        np.testing.assert_array_equal(
            present,
            np.asarray([[True, False], [False, True]], dtype=bool),
        )
        self.assertEqual(domains.shape, (2, 2, output_size, output_size))
        self.assertEqual(int(np.count_nonzero(domains[0, 0])), 64)
        self.assertEqual(int(np.count_nonzero(domains[1, 1])), 32)
        self.assertFalse(domains[0, 1].any())
        self.assertFalse(domains[1, 0].any())
        first_center = np.argwhere(domains[0, 0]).mean(axis=0)
        second_center = np.argwhere(domains[1, 1]).mean(axis=0)
        self.assertTrue(np.all(first_center < second_center))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
