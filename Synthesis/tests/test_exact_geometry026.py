"""Bounded exact parity of the merged026 geometry changes against pinned025."""
import ast
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


HERE = Path(__file__).resolve().parents[1]
VENDOR = HERE / "vendor014"
sys.path.insert(0, str(VENDOR))
from eafd_synthesis import catalog, placement

REFERENCE_SHA = {
    "placement.py": "e8b122bbfc3d4c9b9e1dcec51ad89afd3086924c86734bb834962ecc1de6783f",
    "catalog.py": "8e170e663c14ebda63f6172709154660ccb2f0dee257065e452305028d1ee7b7",
}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reference():
    explicit = os.environ.get("EAFD_REFERENCE025_ROOT")
    if explicit is not None and not explicit.strip():
        pytest.fail("Explicit EAFD_REFERENCE025_ROOT must not be empty")
    root = Path(explicit) if explicit is not None else HERE.parent / "code_production_candidate_025_001"
    refs = {}
    for filename, digest in REFERENCE_SHA.items():
        path = root / "vendor014/eafd_synthesis" / filename
        if not path.is_file():
            pytest.fail(f"Pinned frozen025 reference is required, not skipped: {path}")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Frozen025 pin mismatch: {path}"
        refs[filename[:-3]] = _load(path, "eafd_synthesis." + filename[:-3] + "_reference025")
    assert Path(placement.__file__).resolve() == (VENDOR / "eafd_synthesis/placement.py").resolve()
    assert Path(catalog.__file__).resolve() == (VENDOR / "eafd_synthesis/catalog.py").resolve()
    return SimpleNamespace(**refs)


def _equal(a, b):
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            _equal(x, y)
    else:
        assert a == b


def _definitions(path):
    def visit(nodes, prefix=""):
        result = {}
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                result.update(visit(node.body, prefix + node.name + "."))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result[prefix + node.name] = ast.dump(node, include_attributes=False)
        return result
    return visit(ast.parse(Path(path).read_text()).body)


def test_only_intended_function_bodies_changed(reference):
    # Three optimization areas touch four old functions: bbox/asset,
    # component anchors, and legacy raster rejection. Fine D is unchanged.
    for new, old, changed, added in (
        (catalog, reference.catalog, {"bbox", "Bundle.asset"}, set()),
        (placement, reference.placement, {"source_D_boundary_anchors", "_find_legacy"}, {"_raster_rejection026"}),
    ):
        a, b = _definitions(old.__file__), _definitions(new.__file__)
        assert set(b) - set(a) == added and not set(a) - set(b)
        assert {key for key in a if a[key] != b[key]} == changed


def test_bbox_empty_noncontiguous_and_unsupported_input_parity(reference):
    rng = np.random.default_rng(26026)
    for shape in ((0, 5), (4, 0), (1, 1), (1, 33), (33, 1), (57, 79)):
        for density in (0., .03, 1.):
            m = rng.random(shape) < density
            for view in (m, m.T, m[::-1, ::-1], m[::2, ::2]):
                assert catalog.bbox(view) == reference.catalog.bbox(view)
    for unsupported in (np.zeros(7, bool), np.ones((2, 3, 4), bool), [[0, 1], [0, 0]]):
        result = []
        for fn in (reference.catalog.bbox, catalog.bbox):
            try:
                result.append(("return", fn(unsupported)))
            except Exception as exc:
                result.append((type(exc).__name__, str(exc)))
        assert result[0] == result[1]


@pytest.mark.parametrize("case", ["holes", "threshold32", "fallback2", "disconnected_thin"])
def test_D_anchors_exact_mask_metadata_and_input_preservation(reference, case):
    roi = np.ones((131, 149), bool)
    d = np.zeros_like(roi)
    if case == "holes":
        roi[40:65, 50:79] = False
        d[30:85, 42:99] = roi[30:85, 42:99]
    elif case == "threshold32":
        d[30:35, 30:95] = True
    elif case == "fallback2":
        d[60:70, 60:80] = True
    else:
        d[5:9, 5:10] = True
        d[71:82, 100] = True
        d[111, 130] = True
    before = (roi.copy(), d.copy())
    for r, m in ((roi, d), (roi[::-1, ::-1], d[::-1, ::-1])):
        _equal(reference.placement.source_D_boundary_anchors(r, m), placement.source_D_boundary_anchors(r, m))
    _equal(before, (roi, d))


def test_catalog_asset_cropped_context_excludes_unselected_damage(reference):
    shape = (93, 101)
    roi = np.ones(shape, bool)
    roi[22:26, 24:28] = False
    masks = {f: np.zeros(shape, bool) for f in "CFGD"}
    masks["F"][28:37, 30:42] = True
    masks["G"][33:42, 38:49] = True
    masks["D"][39:47, 44:52] = True  # connected companion through G
    masks["C"][18:22, 21:23] = True  # disconnected damage inside context
    masks["D"][49:53, 22:26] = True  # unselected same-factor component
    rgb = np.arange(np.prod(shape) * 3, dtype=np.uint32).reshape(*shape, 3).astype(np.uint8)
    rawref = {"path": "synthetic", "sha256": "0" * 64, "bytes": 0}
    row = {"id": "fixture", "source_metadata": {},
           "primary_scores": {"factor_scores": {f: .2 for f in "CFGD"}},
           "factor_score_evidence": {f: {"layer_type": "synthetic_test", "mask_ref": rawref} for f in "CFGD"},
           "original_ref": rawref, "ROI_ref": rawref, "portable_metadata_ref": rawref}
    selection = reference.catalog.component_companion_selection(masks, "F")
    fake = SimpleNamespace(rows={"fixture": row}, load=lambda key: (rgb, roi, masks),
                           selection=lambda key, factor: selection)
    original = copy.deepcopy((rgb, roi, masks))
    for context in (0, 24, 120):
        # Reference asset's lazy relative import must use the old anchor too.
        with patch.object(placement, "source_D_boundary_anchors", reference.placement.source_D_boundary_anchors):
            expected = reference.catalog.Bundle.asset(fake, "fixture", "F", context=context)
        actual = catalog.Bundle.asset(fake, "fixture", "F", context=context)
        _equal(expected, actual)
        x0, y0, x1, y1 = actual["original_bbox_xyxy"]
        clean = (roi & ~np.logical_or.reduce(list(masks.values()))) | (selection["core"] & roi)
        assert np.array_equal(actual["context_mask"], clean[y0:y1, x0:x1])
        actual["context_mask"][:] = False
        _equal(original, (rgb, roi, masks))


@pytest.mark.parametrize("shape,count", [((100, 110), 8192), ((100, 110), 8193),
                                         ((512, 1024), 16383), ((512, 1024), 16384)])
def test_raster_thresholds_negative_origins_holes_and_error_priority(reference, shape, count):
    rng = np.random.default_rng(count)
    mask = np.zeros(shape, bool)
    mask.ravel()[[0, -1]] = True
    mask.ravel()[rng.choice(np.arange(1, mask.size - 1), count - 2, replace=False)] = True
    base = np.pad(mask, ((7, 11), (13, 17)))
    for m in (base, base.T, base[::-1, ::-1]):
        yy, xx = np.nonzero(m)
        view = SimpleNamespace(mask=m, ys=yy, xs=xx, support_bounds_xyxy=None)
        xmin, ymin, xmax, ymax = placement._support_bounds(view)
        origin = (-xmin, -ymin)
        px, py = xx - xmin, yy - ymin
        support = m[ymin:ymax + 1, xmin:xmax + 1]
        for kind in ("clear", "false_holes", "geometry_late_overlap_early", "overlap_late"):
            circle = np.ones(support.shape, bool)
            occupied = np.zeros_like(circle)
            if kind == "false_holes":
                circle[~support] = False
                occupied[~support] = True
            elif kind == "geometry_late_overlap_early":
                circle[py[-1], px[-1]] = False
                occupied[py[0], px[0]] = True
            elif kind == "overlap_late":
                occupied[py[-1], px[-1]] = True
            before = (m.copy(), circle.copy(), occupied.copy())
            expected = "geometry" if not circle[py, px].all() else "overlap" if occupied[py, px].any() else None
            assert placement._raster_rejection026(view, origin, occupied, circle) == expected
            _equal(before, (m, circle, occupied))


def _asset(reference, primary, companion):
    h, w = (71, 85) if primary == "C" else (153, 173)
    m = np.zeros((h, w), bool)
    m[12:h - 17, 17:w - 22] = True
    m[20:24, 25:31] = False
    a = {"factor": primary, "donor_id": primary,
         "rgb": np.arange(h * w * 3, dtype=np.uint32).reshape(h, w, 3).astype(np.uint8),
         "mask": m, "context_mask": np.ones_like(m), "original_bbox_xyxy": [0, 0, w, h],
         "native_shape_hw": [h, w], "source_roi_bbox_xyxy": [0, 0, w, h]}
    if primary == "D" or companion:
        d = m.copy()
        if companion:
            d[25:h - 25, 30:w - 30] = False
            a["factor_masks"] = {primary: m.copy(), "D": d}
        anchors, metadata = reference.placement.source_D_boundary_anchors(a["context_mask"], d)
        a.update(source_d_boundary_anchors=anchors, source_d_boundary_anchor_metadata=metadata)
    return a


@pytest.mark.parametrize("primary,companion", [("C", False), ("G", False), ("F", True), ("D", False)])
@pytest.mark.parametrize("blocked", [False, True])
def test_whole_find_eight_cases_exact_views_metadata_errors_and_RNG(reference, primary, companion, blocked):
    asset = _asset(reference, primary, companion)
    circle = placement._circle(256)
    occupied = circle.copy() if blocked else np.zeros_like(circle)
    config = {"max_attempts": 16, "d_min_scale": .65, "d_scale_step": .1,
              "coarse_cfg_fallback023": True}
    rngs = [np.random.default_rng(297), np.random.default_rng(297)]
    outputs = []
    for module, rng in zip((reference.placement, placement), rngs):
        try:
            # The unchanged coarse fallback lazily imports its package's
            # placement module, including that module's exception class.
            with patch.object(sys.modules["eafd_synthesis"], "placement", module):
                view, origin, metadata = module._find_legacy(copy.deepcopy(asset), occupied, circle, rng, config)
            outputs.append(("success", vars(view), origin, metadata))
        except module.PlacementError as exc:
            outputs.append(("failure", str(exc)))
    _equal(outputs[0], outputs[1])
    assert rngs[0].bit_generator.state == rngs[1].bit_generator.state
