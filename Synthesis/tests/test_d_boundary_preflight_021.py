"""Parity checks for the mask-only D boundary preflight against frozen020."""

import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "vendor014"))
from eafd_synthesis import d_boundary_fill as candidate

reference_root = os.environ.get("EAFD_REFERENCE020_ROOT")
if reference_root is not None and not reference_root.strip():
    raise ValueError("Explicit EAFD_REFERENCE020_ROOT must not be empty")
REFERENCE = (Path(reference_root) if reference_root is not None
             else HERE.parent / "code_production_candidate_020_001") / "vendor014/eafd_synthesis/d_boundary_fill.py"
if not REFERENCE.is_file():
    raise FileNotFoundError("Frozen020 D boundary reference is required: " + str(REFERENCE))
spec = importlib.util.spec_from_file_location("d_boundary_reference020", REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def equal(left, right):
    if isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray)
        assert left.dtype == right.dtype and left.shape == right.shape
        assert np.array_equal(left, right)
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    else:
        assert left == right


def fixture():
    n = 64
    y, x = np.ogrid[:n, :n]
    circle = (x - (n - 1) / 2.) ** 2 + (y - (n - 1) / 2.) ** 2 <= (n / 2.) ** 2
    d = circle & (x > 47) & (x < 61) & (abs(y - 31.5) < 8)
    masks = {f: d.copy() if f == "D" else np.zeros_like(circle) for f in "CFGD"}
    owners = np.where(d, 0, -1).astype(np.int32)
    rgb = np.arange(n * n * 3, dtype=np.int64).reshape(n, n, 3).astype(np.uint8)
    return rgb, masks, circle, owners


class DBoundaryPreflightTests(unittest.TestCase):
    def test_success_exact_frozen020_and_plan_reuse(self):
        rgb, masks, circle, owners = fixture()
        kwargs = dict(d_owner_map=owners, max_radial_gap_px=32,
                      max_extension_fraction=1., seed=9)
        plan = candidate.preflight_d_boundary(
            masks, circle, d_owner_map=owners, max_radial_gap_px=32,
            max_extension_fraction=1.)
        with mock.patch.object(candidate, "_ray_scan", side_effect=AssertionError("geometry repeated")):
            reused = candidate.fill_d_boundary(rgb, masks, circle, preflight=plan, **kwargs)
        ordinary = candidate.fill_d_boundary(rgb, masks, circle, **kwargs)
        frozen = reference.fill_d_boundary(rgb, masks, circle, **kwargs)
        equal(frozen, ordinary)
        equal(frozen, reused)

    def test_cap_rejection_and_diagnostics_exact_frozen020(self):
        rgb, masks, circle, owners = fixture()
        kwargs = dict(d_owner_map=owners, max_radial_gap_px=32,
                      max_extension_fraction=.1)
        with self.assertRaises(reference.DBoundaryFillError) as expected:
            reference.fill_d_boundary(rgb, masks, circle, **kwargs)
        with self.assertRaises(candidate.DBoundaryFillError) as actual:
            candidate.preflight_d_boundary(masks, circle, **kwargs)
        equal((str(expected.exception), expected.exception.diagnostics),
              (str(actual.exception), actual.exception.diagnostics))

    def test_mask_only_texture_source_rejection_exact_frozen020(self):
        rgb, masks, circle, owners = fixture()
        pure = np.zeros_like(circle)
        pure[30, 52] = True
        kwargs = dict(d_owner_map=owners, source_pure_d_mask=pure,
                      max_radial_gap_px=32, max_extension_fraction=1.)
        with self.assertRaises(reference.DBoundaryFillError) as expected:
            reference.fill_d_boundary(rgb, masks, circle, **kwargs)
        with self.assertRaises(candidate.DBoundaryFillError) as actual:
            candidate.preflight_d_boundary(masks, circle, **kwargs)
        equal((str(expected.exception), expected.exception.diagnostics),
              (str(actual.exception), actual.exception.diagnostics))

    def test_stale_input_or_policy_cannot_reuse_plan(self):
        rgb, masks, circle, owners = fixture()
        kwargs = dict(d_owner_map=owners, max_radial_gap_px=32,
                      max_extension_fraction=1., seed=9)
        plan = candidate.preflight_d_boundary(
            masks, circle, d_owner_map=owners, max_radial_gap_px=32,
            max_extension_fraction=1.)
        with self.assertRaisesRegex(candidate.DBoundaryFillError, "preflight input or policy changed"):
            candidate.fill_d_boundary(rgb, masks, circle, preflight=plan,
                                      d_owner_map=owners, max_radial_gap_px=31,
                                      max_extension_fraction=1., seed=9)
        changed = {f: v.copy() for f, v in masks.items()}
        changed["C"][30, 52] = True
        with self.assertRaisesRegex(candidate.DBoundaryFillError, "preflight input or policy changed"):
            candidate.fill_d_boundary(rgb, changed, circle, preflight=plan, **kwargs)


if __name__ == "__main__":
    unittest.main()
