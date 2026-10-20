import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_cache_22000 as b


def ref(path, relative=None):
    data = path.read_bytes()
    return {"path": str(relative if relative is not None else path),
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def write_json(path, value):
    path.write_bytes(b.canonical(value))
    return ref(path)


def scores(values=(0.0, .024470383079224813, .0075138521284425115, 0.0)):
    factors = dict(zip(b.FACTORS, values))
    total = sum(factors[k] * b.WEIGHTS[k] for k in b.FACTORS)
    return {"factor_scores": factors, "weighted_sum": total,
            "weighted_sum_normalized_by_fixed_maximum": total / b.MAXIMUM,
            "label_policy": "negative_original_score_inheritance"}


def test_scores_keep_negative_observed_zero_and_float_precision():
    saved = scores()
    row = {"scores": copy.deepcopy(saved)}
    result, targets = b.score_targets(row, {"scores": saved})
    assert result is saved
    assert targets[0] == 0
    assert targets[1] == .024470383079224813
    assert b.canonical(result) == b.canonical(row["scores"])
    assert result["weighted_sum"] > 0


def test_scores_disagreeing_latest_metadata_rejected():
    saved = scores()
    altered = copy.deepcopy(saved)
    altered["weighted_sum"] += .1
    with pytest.raises(ValueError, match="Latest metadata"):
        b.score_targets({"scores": saved}, {"scores": altered})


@pytest.mark.parametrize("field", ["weighted_sum", "weighted_sum_normalized_by_fixed_maximum"])
def test_formula_is_checked_without_target_rewrite(field):
    altered = scores()
    altered[field] += .1
    with pytest.raises(ValueError, match="target formula"):
        b.score_targets({"scores": altered}, {"scores": altered})


def test_alpha_is_independent_D_including_black_RGB_and_overlap():
    rgba = np.zeros((3, 5, 4), np.uint8)
    rgba[0, 0, 3] = 255
    rgba[1, 2, :] = 255
    rgba[2, 4, :2] = 255
    planes = b.factor_planes(rgba)
    assert planes[:, 0, 0].tolist() == [False, False, False, True]
    assert planes[:, 1, 2].tolist() == [True, True, True, True]
    packed = b.pack_masks(planes)
    assert packed.shape == (4, 2)
    assert np.array_equal(b.unpack_masks(packed, (3, 5)), planes)
    assert not b.unpack_masks(packed, (3, 5))[:, 0, 1].any()


def test_nonbinary_membership_is_rejected():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 0, 3] = 128
    with pytest.raises(ValueError, match="binary"):
        b.factor_planes(rgba)


def test_packed_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="packed mask"):
        b.unpack_masks(np.zeros((3, 5), np.uint8), (3, 5))


def test_raw_sha_corruption_is_detected(tmp_path):
    path = tmp_path / "source.json"
    path.write_bytes(b'{"x":1}')
    expected = ref(path)
    path.write_bytes(b'{"x":2}')
    with pytest.raises(ValueError, match="raw pin"):
        b.stable_read(path, expected)


def test_path_guard_preserves_source_and_existing_output(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for output in [source, source / "cache", tmp_path]:
        with pytest.raises(ValueError, match="separate"):
            b.guard_output(source, output)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="preserved"):
        b.guard_output(source, existing)
    with pytest.raises(ValueError, match="relative"):
        b.safe_source_path(source, {"path": "../image.png"})
    outside = tmp_path / "outside"
    outside.write_bytes(b"x")
    (source / "escape").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        b.safe_source_path(source, {"path": "escape"})


def test_native_circle_exact_approved_roi():
    roi = b.circle_roi()
    assert roi.shape == (2048, 2048)
    assert int(roi.sum()) == 3294288
    assert not roi[0, 0]
    assert roi[0, 1023]
    assert np.array_equal(roi, np.flipud(np.fliplr(roi)))


def source_sample(tmp_path, bad_negative=False):
    source, output = tmp_path / "source", tmp_path / "cache"
    source.mkdir()
    output.mkdir()
    (source / "samples").mkdir()
    (output / "samples").mkdir()
    sid = "negative_000000"
    sample = source / "samples" / sid
    sample.mkdir()
    roi = b.circle_roi()
    rgb = np.zeros((2048, 2048, 3), np.uint8)
    rgb[roi] = [102, 98, 89]
    rgb[800:805, 900:905] = [13, 17, 22]
    rgba = np.zeros((2048, 2048, 4), np.uint8)
    rgba[800:820, 900:920, 1] = 255
    rgba[805:815, 905:915, 2] = 255
    rgba[810:812, 910:913, 3] = 255
    if bad_negative:
        rgba[800:802, 900:902, 0] = 255
    Image.fromarray(rgb).save(sample / "image.png")
    Image.fromarray(rgba).save(sample / "masks_rgba.png")
    values = (.1 if bad_negative else 0, .02, .01, .001)
    saved = scores(values)
    metadata = {"id": sid, "image_class": 0, "mask_channel_order": b.FACTORS,
                "split": "unassigned", "geometry": {"ROI_pixels": b.ROI_PIXELS}, "scores": saved}
    write_json(sample / "metadata.json", metadata)
    refs = {name: ref(sample / name, "samples/" + sid + "/" + name)
            for name in ("image.png", "masks_rgba.png", "metadata.json")}
    row = {"id": sid, "image_class": 0, "index": 0, "metadata_ref": refs["metadata.json"],
           "artifact_refs": refs, "scores": saved,
           "factor_pixels": dict(zip(b.FACTORS, [int(x.sum()) for x in b.factor_planes(rgba)])),
           "RGB_pixel_sha256": b.sha(rgb.tobytes())}
    return source, output, row, rgb, rgba


def test_written_native_cache_reopens_exact_rgb_and_all_planes(tmp_path):
    source, output, row, rgb, rgba = source_sample(tmp_path)
    b.worker_init(source, output, 0)
    sid, ordinal, raw, digest = b.write_sample((0, row))
    payload = json.loads(raw)
    assert sid == "negative_000000" and ordinal == 0 and digest == b.sha(raw)
    assert payload["sum_target"] == row["scores"]["weighted_sum"]
    assert payload["factor_target4"][0] == 0
    assert payload["sum_valid"] and all(payload["score_valid"])
    assert payload["split"] == "unassigned"
    cached_rgb = np.load(output / payload["native_rgb_ref"]["path"], mmap_mode="r")
    assert isinstance(cached_rgb, np.memmap)
    assert np.array_equal(rgb, cached_rgb)
    with np.load(output / payload["masks_ref"]["path"], allow_pickle=False) as masks:
        decoded = b.unpack_masks(masks["masks_packed"], masks["shape_hw"])
    assert np.array_equal(decoded, b.factor_planes(rgba))
    assert decoded[:, 810, 910].tolist() == [False, True, True, True]
    for key, raw_ref in payload["source_refs"].items():
        assert ref(Path(raw_ref["path"])) == raw_ref


def test_latest_negative_C_contract_rejected_before_cache_creation(tmp_path):
    source, output, row, _, _ = source_sample(tmp_path, bad_negative=True)
    b.worker_init(source, output, 0)
    with pytest.raises(ValueError, match="negative C"):
        b.write_sample((0, row))
    assert not (output / "samples" / row["id"]).exists()


def test_full_source_completion_and_actual_return_binding(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    rows = [{"id": f"{label}_{i:06d}", "image_class": cls, "index": i,
             "independent_audit": {"status": "PASS"}}
            for label, cls in (("positive", 1), ("negative", 0))
            for i in range(b.COUNTS[label])]
    manifest = {"status": b.SOURCE_COMPLETE, "counts": b.COUNTS,
                "requested_counts": b.COUNTS, "samples": rows}
    mp = write_json(source / "manifest.json", manifest)
    cp = write_json(source / "completion.json", {"status": b.SOURCE_COMPLETE,
        "counts": b.COUNTS, "requested_counts": b.COUNTS, "failed_count": 0, "manifest_ref": mp})
    actual = {"status": "PASS_DRIVER_RETURN_AND_EXACT_COMPLETION", "actual_returncode": 0,
              "supervisor_error": None, "completion": {"manifest_ref": mp, "completion_ref": cp}}
    ap = write_json(tmp_path / "actual_return.json", actual)
    verified, pins = b.verify_source_closure(source, mp, cp, ap)
    assert len(verified) == 22000 and pins["manifest"]["sha256"] == mp["sha256"]
    actual["completion"]["manifest_ref"] = dict(mp, sha256="0" * 64)
    ap = write_json(tmp_path / "actual_return.json", actual)
    with pytest.raises(ValueError, match="binding mismatch"):
        b.verify_source_closure(source, mp, cp, ap)
