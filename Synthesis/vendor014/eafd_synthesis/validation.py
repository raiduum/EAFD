"""Independent artifact checks for the 2048 synthesis contract.

Current positive scores are recomputed from final masks, final ROI, and verified
source confidence. Negative scores retain accepted original labels. Native
component scores remain distinct source evidence. Geometry reconstruction is
independent of placement; score replay uses the shared versioned formula modules.
No check creates a calibrated probability or certifies visual realism.
"""
from functools import lru_cache
from collections.abc import Mapping
import math
import hashlib
from numbers import Integral, Real

import numpy as np
from scipy import ndimage


SIZE = 2048
FACTORS = ("C", "F", "G", "D")
WEIGHTS = {
    "C": 5.3907350237794,
    "F": 2.3103150101911716,
    "G": 2.3103150101911716,
    "D": 0.7701050033970571,
}
WEIGHTED_MAXIMUM = math.fsum(WEIGHTS.values())


@lru_cache(maxsize=1)
def _expected_circle():
    coordinates = np.arange(SIZE, dtype=np.float64) - (SIZE - 1) / 2
    circle = coordinates[:, None] ** 2 + coordinates[None, :] ** 2 <= (SIZE / 2) ** 2
    circle.flags.writeable = False
    return circle


@lru_cache(maxsize=1)
def _circle_boundary_band():
    coordinates = np.arange(SIZE, dtype=np.float64) - (SIZE - 1) / 2
    distance_squared = coordinates[:, None] ** 2 + coordinates[None, :] ** 2
    band = _expected_circle() & (distance_squared >= (SIZE / 2 - 32) ** 2)
    band.flags.writeable = False
    return band


def _finite_number(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) and value >= 0


def _scale(value):
    values = value if isinstance(value, (list, tuple)) else (value, value)
    if len(values) != 2 or not all(_finite_number(v) and v > 0 for v in values):
        return None
    return tuple(float(v) for v in values)


def _close(left, right):
    return math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-12)


def _rounded_isotropic_resize(scale, placement):
    """A reported unequal XY scale is valid only as integer-rounding evidence."""
    if not isinstance(placement, dict):
        return False
    source = placement.get("resize_source_wh")
    target = placement.get("resize_target_wh")
    requested = placement.get("requested_isotropic_scale")
    if not (isinstance(source, (list, tuple)) and isinstance(target, (list, tuple))
            and len(source) == len(target) == 2
            and all(_integer(v) and v > 0 for v in (*source, *target))
            and _finite_number(requested) and requested > 0):
        return False
    return (all(target[i] == max(1, round(source[i] * requested)) for i in (0, 1))
            and all(_close(scale[i], target[i] / source[i]) for i in (0, 1)))


def _placement_resize_evidence(record, requested_scale, actual_scale):
    """Read either explicit resize dimensions or the placement affine record."""
    if _fine_D_rasterization(record) is not None:
        try:
            _fine_D_parameters(record)
            return True
        except (ValueError, TypeError, KeyError):
            return False
    placement = record.get("placement", {})
    if not isinstance(placement, dict):
        return False
    if "resize_source_wh" in placement:
        requested = placement.get("requested_isotropic_scale")
        return (_finite_number(requested) and _close(requested_scale[0], requested_scale[1])
                and _close(requested, requested_scale[0])
                and _rounded_isotropic_resize(actual_scale, placement))
    transform = placement.get("transform")
    if not isinstance(transform, dict):
        return False
    source_hw = transform.get("source_crop_shape_hw")
    final_hw = transform.get("transformed_crop_shape_hw")
    rotation = transform.get("rotation_degrees_ccw")
    if not (isinstance(source_hw, (list, tuple)) and isinstance(final_hw, (list, tuple))
            and len(source_hw) == len(final_hw) == 2
            and all(_integer(v) and v > 0 for v in (*source_hw, *final_hw))
            and _integer(rotation) and rotation in (0, 90, 180, 270)
            and _close(requested_scale[0], requested_scale[1])):
        return False
    source_wh = list(reversed(source_hw))
    target_wh = list(final_hw) if rotation % 180 else list(reversed(final_hw))
    return _rounded_isotropic_resize(actual_scale, {
        "resize_source_wh": source_wh,
        "resize_target_wh": target_wh,
        "requested_isotropic_scale": requested_scale[0],
    })


def _raster_checks(image, masks, roi):
    issues = []
    geometry = {
        "scope": "final_visible_masks_and_final_ROI_only",
        "raster_checks_modify_scores": False,
        "connectivity": 8,
        "factors": {},
        "pairwise_overlap_pixels": {},
    }

    def problem(code, message, factor=None):
        issue = {"code": code, "message": message}
        if factor is not None:
            issue["factor"] = factor
        issues.append(issue)

    valid_image = isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.shape == (SIZE, SIZE, 3)
    if not valid_image:
        problem("IMAGE_FORMAT", "Image must be uint8 RGB with shape (2048, 2048, 3).")
    valid_roi = isinstance(roi, np.ndarray) and roi.dtype == np.bool_ and roi.shape == (SIZE, SIZE)
    if not valid_roi:
        problem("ROI_FORMAT", "ROI must be a Boolean array with shape (2048, 2048).")
    else:
        if not np.array_equal(roi, _expected_circle()):
            problem("ROI_NOT_CANONICAL_CIRCLE", "ROI differs from the exact pixel-centred radius-1024 circle.")
        geometry["ROI_pixels"] = int(np.count_nonzero(roi))
        if valid_image:
            outside_nonblack = int(np.count_nonzero(np.any(image[~roi] != 0, axis=1)))
            geometry["outside_ROI_nonblack_pixels"] = outside_nonblack
            if outside_nonblack:
                problem("OUTSIDE_ROI_NOT_BLACK", "Image pixels outside the ROI must be exactly black.")

    valid_masks = {}
    if not isinstance(masks, dict):
        problem("MASKS_FORMAT", "Masks must be a dictionary with exactly C, F, G, D.")
    else:
        if set(masks) != set(FACTORS):
            problem("MASK_KEYS", "Masks must contain exactly C, F, G, D.")
        for factor in FACTORS:
            mask = masks.get(factor)
            if not (isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == (SIZE, SIZE)):
                problem("MASK_FORMAT", "Factor mask must be Boolean with shape (2048, 2048).", factor)
                continue
            valid_masks[factor] = mask
            pixels = int(np.count_nonzero(mask))
            _, components = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
            values = {"visible_pixels": pixels, "connected_components_8": int(components)}
            if valid_roi:
                outside = int(np.count_nonzero(mask & ~roi))
                values["outside_ROI_pixels"] = outside
                values["area_ratio_to_ROI"] = pixels / geometry["ROI_pixels"] if geometry["ROI_pixels"] else None
                if outside:
                    problem("MASK_OUTSIDE_ROI", "Factor mask contains pixels outside the ROI.", factor)
            geometry["factors"][factor] = values
        if len(valid_masks) == 4:
            occupancy = sum((mask.astype(np.uint8) for mask in valid_masks.values()), np.zeros((SIZE, SIZE), dtype=np.uint8))
            geometry["all_factor_union_pixels"] = int(np.count_nonzero(occupancy))
            geometry["multiply_labelled_pixels"] = int(np.count_nonzero(occupancy > 1))
            for position, first in enumerate(FACTORS):
                for second in FACTORS[position + 1:]:
                    geometry["pairwise_overlap_pixels"][first + second] = int(np.count_nonzero(valid_masks[first] & valid_masks[second]))

    return issues, geometry, valid_masks


def validate_sample(image, masks, roi, metadata, *, contribution_masks=None, primary_core_masks=None,
                    synthetic_extensions=None, extension_masks=None, extension_source_flat_indices=None,
                    gap_completion=None, gap_pre_fill_valid=None, gap_source_flat_indices=None, gap_pre_fill_masks=None):
    """Return ``{status, issues, geometry}`` without changing any input.

    The canonical circle uses native pixel centres: centre (1023.5, 1023.5),
    radius 1024. Positive C/F/G use unit scale; a non-unit D scale requires
    ``factors.D.placement.edge_fit=true``. D must actually touch the circle's
    inner 32-pixel boundary band. Positive overlaps fail by default;
    ``placement_policy.allow_factor_overlap=true`` records an explicit policy
    exception. Negative original overlaps and joint surface resizing are allowed.
    """
    if _is_companion_sample(metadata):
        return _validate_companion_sample(image, masks, roi, metadata,
            contribution_masks=contribution_masks, primary_core_masks=primary_core_masks,
            synthetic_extensions=synthetic_extensions, extension_masks=extension_masks,
            extension_source_flat_indices=extension_source_flat_indices,
            gap_completion=gap_completion, gap_pre_fill_valid=gap_pre_fill_valid,
            gap_source_flat_indices=gap_source_flat_indices, gap_pre_fill_masks=gap_pre_fill_masks)
    issues, geometry, valid_masks = _raster_checks(image, masks, roi)
    gap_result = _gap_completion_checks(metadata,image,valid_masks,roi,gap_pre_fill_masks,
        gap_completion,gap_pre_fill_valid,gap_source_flat_indices)
    issues.extend(gap_result["issues"])
    if gap_result["active"]:geometry["gap_completion"] = gap_result["measurements"]

    if synthetic_extensions or extension_masks or extension_source_flat_indices or metadata.get("synthetic_extensions"):
        issues.append({"code": "D_EXTENSION_NONPOSITIVE", "message": "Synthetic D extensions are supported only by the explicit current positive companion policy."})

    def problem(code, message, factor=None):
        item = {"code": code, "message": message}
        if factor is not None:
            item["factor"] = factor
        issues.append(item)

    if not isinstance(metadata, dict):
        problem("METADATA_FORMAT", "Metadata must be a dictionary.")
        return {"status": "FAIL", "issues": issues, "geometry": geometry}
    if not isinstance(metadata.get("id"), str) or not metadata["id"]:
        problem("SAMPLE_ID", "Metadata requires a nonempty sample id.")
    if not isinstance(metadata.get("schema"), str) or not metadata["schema"]:
        problem("SCHEMA", "Metadata requires a nonempty schema identifier.")
    image_class = metadata.get("image_class")
    class_valid = _integer(image_class) and image_class in (0, 1)
    if not class_valid:
        problem("IMAGE_CLASS", "image_class must be integer 0 or 1.")
    source = metadata.get("source")
    if not isinstance(source, dict):
        problem("SOURCE_FORMAT", "Metadata source must be a dictionary.")
        source = {}
    source_key = "background_id" if image_class == 1 else "negative_id"
    if class_valid and (not isinstance(source.get(source_key), str) or not source[source_key]):
        problem("SOURCE_ID", "The original " + source_key + " must be recorded.")

    factor_metadata = metadata.get("factors")
    if not isinstance(factor_metadata, dict):
        problem("FACTOR_METADATA", "Metadata factors must contain C, F, G, D.")
        factor_metadata = {}
    if set(factor_metadata) != set(FACTORS):
        problem("FACTOR_METADATA_KEYS", "Metadata factors must contain exactly C, F, G, D.")
    scores = metadata.get("scores")
    if not isinstance(scores, dict):
        problem("SCORES_FORMAT", "Scores must be a dictionary.")
        scores = {}
    inherited = scores.get("factor_scores")
    if not isinstance(inherited, dict):
        problem("FACTOR_SCORES_FORMAT", "factor_scores must contain C, F, G, D.")
        inherited = {}
    if set(inherited) != set(FACTORS):
        problem("FACTOR_SCORE_KEYS", "factor_scores must contain exactly C, F, G, D.")
    expected_policy = "donor_factor_score_inheritance" if image_class == 1 else "negative_original_score_inheritance"
    if class_valid and scores.get("label_policy") != expected_policy:
        problem("LABEL_POLICY", "Score inheritance policy does not match image_class.")

    donors = {}
    declared_scales = {}
    for factor in FACTORS:
        record = factor_metadata.get(factor)
        if not isinstance(record, dict):
            problem("FACTOR_RECORD", "Each factor requires a metadata record.", factor)
            continue
        donor = record.get("donor_id")
        donors[factor] = donor
        actual_pixels = geometry["factors"].get(factor, {}).get("visible_pixels")
        declared_pixels = record.get("visible_pixels")
        source_pixels = record.get("source_mask_pixels")
        if not _integer(declared_pixels) or (actual_pixels is not None and declared_pixels != actual_pixels):
            problem("VISIBLE_PIXEL_COUNT", "visible_pixels must match the actual output mask.", factor)
        if not _integer(source_pixels):
            problem("SOURCE_PIXEL_COUNT", "source_mask_pixels must be a nonnegative integer.", factor)
        elif actual_pixels is not None:
            geometry["factors"][factor]["source_mask_pixels"] = int(source_pixels)
            geometry["factors"][factor]["visible_to_source_pixel_ratio"] = actual_pixels / source_pixels if source_pixels else None
        score_values = (record.get("score"), record.get("source_score"), inherited.get(factor))
        if not all(_finite_number(v) and 0 <= v <= 1 for v in score_values):
            problem("FACTOR_SCORE_VALUE", "Source, factor, and final inherited scores must be finite numbers in [0,1].", factor)
        elif not (_close(score_values[0], score_values[1]) and _close(score_values[0], score_values[2])):
            problem("SCORE_INHERITANCE", "Factor score must equal its source score and final factor_scores entry.", factor)
        scale = _scale(record.get("scale"))
        if scale is None:
            problem("FACTOR_SCALE", "Factor scale must be positive finite scalar or XY pair.", factor)
        else:
            declared_scales[factor] = scale
        actual_scale = _scale(record["scale_xy"]) if "scale_xy" in record else scale
        if "scale_xy" in record and actual_scale is None:
            problem("ACTUAL_FACTOR_SCALE", "scale_xy must contain positive finite actual native-to-resized XY factors.", factor)
        if "confidence" in record and not (_finite_number(record["confidence"]) and 0 <= record["confidence"] <= 1):
            problem("CONFIDENCE_VALUE", "Recorded confidence must be finite and in [0,1]; it is not a new probability estimate.", factor)
        if image_class == 1 and class_valid:
            absent_c = factor == "C" and actual_pixels == 0
            if absent_c:
                if donor is not None or source_pixels != 0 or not all(_finite_number(v) and v == 0 for v in score_values):
                    problem("ABSENT_C", "Omitted C requires null donor, empty source/output mask, and C score 0.", factor)
            else:
                if not isinstance(donor, str) or not donor:
                    problem("DONOR_ID", "Each included positive factor requires an original donor id.", factor)
                if actual_pixels == 0 or source_pixels == 0:
                    problem("EMPTY_POSITIVE_FACTOR", "Included positive factors require nonempty source and visible masks.", factor)
            if factor in ("C", "F", "G") and ((scale is not None and scale != (1.0, 1.0)) or (actual_scale is not None and actual_scale != (1.0, 1.0))):
                problem("FORBIDDEN_FACTOR_SCALING", "Positive C/F/G may not be scaled.", factor)
            if factor in ("C", "F", "G") and actual_pixels is not None and _integer(source_pixels) and actual_pixels != source_pixels:
                problem("POSITIVE_FACTOR_PIXEL_LOSS", "Positive C/F/G must retain every source-mask pixel under rigid placement.", factor)
            if factor == "D" and factor in valid_masks:
                edge_pixels = int(np.count_nonzero(valid_masks[factor] & _circle_boundary_band()))
                geometry["factors"][factor]["circle_boundary_band32_pixels"] = edge_pixels
                if not edge_pixels:
                    problem("D_NOT_AT_CIRCLE_EDGE", "Positive D must intersect the exact circle's inner 32-pixel boundary band.", factor)
                if scale is not None and actual_scale is not None:
                    needs_resize_proof = scale != (1.0, 1.0) or actual_scale != (1.0, 1.0)
                    if not _close(scale[0], scale[1]):
                        # Older standalone records can encode actual XY factors
                        # directly in scale, paired with explicit requested scale.
                        if "scale_xy" in record or not _rounded_isotropic_resize(scale, record.get("placement")):
                            problem("D_ANISOTROPIC_SCALING", "D requested scale must be isotropic; unequal effective XY factors require verified integer rounding.", factor)
                    elif needs_resize_proof and not _placement_resize_evidence(record, scale, actual_scale):
                        problem("D_RESIZE_METADATA", "Resized D requires dimensions and actual XY scale matching integer-rounded isotropic resizing.", factor)
            if factor == "D" and ((scale is not None and scale != (1.0, 1.0)) or (actual_scale is not None and actual_scale != (1.0, 1.0))):
                placement = record.get("placement", {})
                if not isinstance(placement, dict) or placement.get("edge_fit") is not True:
                    problem("D_SCALE_WITHOUT_EDGE_FIT", "Non-unit D scaling requires an explicit edge-fit placement.", factor)
        elif image_class == 0 and class_valid:
            if donor != source.get("negative_id"):
                problem("NEGATIVE_DONOR", "Every negative factor must inherit from the same negative original.", factor)
            if factor == "C" and (actual_pixels != 0 or source_pixels != 0 or not all(_finite_number(v) and v == 0 for v in score_values)):
                problem("NEGATIVE_C_NOT_ZERO", "Negative C is explicitly absent and must have empty mask and score 0.", factor)

    if class_valid and image_class == 0 and len(declared_scales) == 4:
        scales = list(declared_scales.values())
        if any(not _close(s[0], s[1]) for s in scales) or any(not (_close(s[0], scales[0][0]) and _close(s[1], scales[0][1])) for s in scales[1:]):
            problem("NEGATIVE_JOINT_SCALE", "Negative factor masks must share the same isotropic surface normalization scale.")

    if class_valid and image_class == 1:
        selected = [donors.get(f) for f in ("F", "G", "D")]
        if not all(isinstance(d, str) and d for d in selected) or len(set(selected)) != 3:
            problem("FGD_DONORS_NOT_DISTINCT", "Positive F, G, and D must come from three distinct originals.")
        placement_policy = metadata.get("placement_policy", {})
        if not isinstance(placement_policy, dict):
            problem("PLACEMENT_POLICY", "placement_policy must be a dictionary when supplied.")
            placement_policy = {}
        allow_overlap = placement_policy.get("allow_factor_overlap", False)
        if not isinstance(allow_overlap, bool):
            problem("OVERLAP_POLICY", "allow_factor_overlap must be an explicit Boolean.")
            allow_overlap = False
        if not allow_overlap and geometry.get("multiply_labelled_pixels", 0):
            problem("POSITIVE_FACTOR_OVERLAP", "Positive factor masks overlap under the no-overlap policy.")
    if all(_finite_number(inherited.get(f)) and 0 <= inherited[f] <= 1 for f in FACTORS):
        expected_sum = math.fsum(WEIGHTS[f] * inherited[f] for f in FACTORS)
        for key, expected in (("weighted_sum", expected_sum), ("weighted_sum_normalized_by_fixed_maximum", expected_sum / WEIGHTED_MAXIMUM)):
            actual = scores.get(key)
            if not _finite_number(actual) or not _close(actual, expected):
                problem("WEIGHTED_SUM", key + " must use the unchanged original weights and fixed maximum.")
    return {"status": "FAIL" if issues else "PASS", "issues": issues, "geometry": geometry}


def validate_source_binding(metadata, source_rows, *, source_masks=None, native_selection_masks=None, contribution_masks=None, source_rois=None, scoring_contract=None, scoring_contract_ref=None,
                            synthetic_extensions=None, extension_masks=None, extension_source_flat_indices=None, output_image=None,
                            gap_completion=None, gap_pre_fill_valid=None, gap_source_flat_indices=None, gap_pre_fill_masks=None):
    """Validate source binding, geometry, and the explicitly selected score policy.

    ``source_rows`` is the source-pinned ``Bundle.rows`` mapping, keyed by
    collection/id. The caller must have verified those portable metadata files;
    this function does no filesystem reads and never trusts a generated record's
    self-reported source_score as the authority. For version2 positives,
    source_geometry_status covers pinned identities/closure/transform and D
    source-boundary-anchor checks under the current final policy;
    component_score_status covers source-ROI selected-component remeasurement;
    score_status covers the explicit final output score policy. The shared
    versioned scoring implementations are replayed from verified source arrays.
    Current positives are rescored from final masks and source confidence;
    negatives retain accepted source scores. Historical explicit label policies
    remain separate branches for regression tests and old diagnostic artifacts.
    """
    if _is_companion_sample(metadata):
        return _validate_companion_sources(metadata, source_rows,
            source_masks=source_masks, native_selection_masks=native_selection_masks,
            contribution_masks=contribution_masks, source_rois=source_rois,
            scoring_contract=scoring_contract, scoring_contract_ref=scoring_contract_ref,
            synthetic_extensions=synthetic_extensions, extension_masks=extension_masks,
            extension_source_flat_indices=extension_source_flat_indices, output_image=output_image,
            gap_completion=gap_completion, gap_pre_fill_valid=gap_pre_fill_valid,
            gap_source_flat_indices=gap_source_flat_indices, gap_pre_fill_masks=gap_pre_fill_masks)
    issues = []
    checked = []
    if synthetic_extensions or extension_masks or extension_source_flat_indices or metadata.get("synthetic_extensions"):
        issues.append({"code": "D_EXTENSION_NONPOSITIVE", "message": "Original-score inheritance cannot carry new synthetic D extension membership."})

    def problem(code, message, factor=None):
        item = {"code": code, "message": message}
        if factor is not None:
            item["factor"] = factor
        issues.append(item)

    if not isinstance(metadata, dict) or not isinstance(source_rows, Mapping):
        return {"status": "FAIL", "issues": [{"code": "SOURCE_BINDING_FORMAT", "message": "Metadata and accepted source mapping are required."}], "checked_sources": []}
    sources = metadata.get("source", {})
    factors = metadata.get("factors", {})
    scores = metadata.get("scores", {})
    if not all(isinstance(x, dict) for x in (sources, factors, scores)):
        return {"status": "FAIL", "issues": [{"code": "SOURCE_BINDING_FORMAT", "message": "source/factors/scores must be dictionaries."}], "checked_sources": []}
    values = scores.get("factor_scores", {})
    if not isinstance(values, dict) or set(values) != set(FACTORS) or set(factors) != set(FACTORS):
        problem("SOURCE_FACTOR_KEYS", "Exactly C/F/G/D source-bound factor scores and records are required.")
        values = values if isinstance(values, dict) else {}

    def exact_score(value, expected):
        return _finite_number(value) and _finite_number(expected) and float(value) == float(expected)

    def accepted(summary, expected_collection, role):
        if not isinstance(summary, dict) or not isinstance(summary.get("key"), str):
            problem("SOURCE_SUMMARY", role + " requires its accepted source key and raw references.")
            return None
        key = summary["key"]
        row = source_rows.get(key)
        if not isinstance(row, dict):
            problem("SOURCE_NOT_ACCEPTED", role + " is absent from the accepted source mapping.")
            return None
        if row.get("collection") != expected_collection or key != expected_collection + "/" + str(row.get("id")):
            problem("SOURCE_COLLECTION", role + " does not belong to the required source collection.")
        if summary.get("id") != row.get("id") or summary.get("collection") != row.get("collection"):
            problem("SOURCE_IDENTITY", role + " source identity disagrees with accepted metadata.")
        for output_name, row_name in (("original_ref", "original_ref"), ("ROI_ref", "ROI_ref"), ("metadata_ref", "portable_metadata_ref")):
            if not isinstance(row.get(row_name), dict) or summary.get(output_name) != row[row_name]:
                problem("SOURCE_SUMMARY_REF", role + " " + output_name + " does not match the accepted raw reference.")
        if summary.get("original_sha256") != row.get("original_ref", {}).get("sha256"):
            problem("SOURCE_ORIGINAL_HASH", role + " original SHA is not the accepted original image SHA.")
        checked.append(key)
        return row

    def factor_matches(factor, row):
        record = factors.get(factor)
        if not isinstance(record, dict):
            problem("SOURCE_FACTOR_RECORD", "Missing factor record.", factor)
            return
        expected = row.get("primary_scores", {}).get("factor_scores", {}).get(factor)
        evidence = row.get("factor_score_evidence", {}).get(factor, {})
        if not (_finite_number(expected) and 0 <= expected <= 1 and row.get("primary_scores", {}).get("score_available", {}).get(factor) is True):
            problem("SOURCE_SCORE_UNAVAILABLE", "Accepted source lacks an available numeric score.", factor)
            return
        if not exact_score(evidence.get("score"), expected):
            problem("SOURCE_EVIDENCE_SCORE", "Accepted evidence and accepted primary score disagree.", factor)
        if not all(exact_score(v, expected) for v in (record.get("score"), record.get("source_score"), values.get(factor))):
            problem("SOURCE_SCORE_MISMATCH", "Generated factor/source/final score must equal the actual accepted source score.", factor)
        if record.get("donor_id") != row.get("id"):
            problem("SOURCE_DONOR_ID", "Generated donor id differs from accepted source.", factor)
        refs = record.get("source_refs", {})
        if not isinstance(refs, dict):
            refs = {}
        if refs.get("metadata_ref") != row.get("portable_metadata_ref") or refs.get("score_evidence_mask_ref") != evidence.get("mask_ref"):
            problem("SOURCE_FACTOR_REFS", "Factor metadata/evidence mask pins do not match the accepted factor.", factor)
        for name in ("original_ref", "ROI_ref"):
            if name in refs and refs[name] != row.get(name):
                problem("SOURCE_FACTOR_REFS", "Optional " + name + " differs from accepted source.", factor)
        if record.get("score_evidence_layer") != evidence.get("layer_type"):
            problem("SOURCE_EVIDENCE_LAYER", "The score evidence layer differs from accepted source.", factor)
        source_metadata = row.get("source_metadata", {})
        expected_uncertainty = source_metadata.get("uncertainty_resolution", {}).get("resolved_factors", {}).get(factor)
        expected_authority = source_metadata.get("factor_authority", {}).get(factor)
        if "uncertainty" in record and record["uncertainty"] != expected_uncertainty:
            problem("SOURCE_UNCERTAINTY_CHANGED", "Copied score uncertainty metadata differs from accepted source.", factor)
        if "source_factor_authority" in record and record["source_factor_authority"] != expected_authority:
            problem("SOURCE_AUTHORITY_CHANGED", "Copied factor authority differs from accepted source.", factor)

    image_class = metadata.get("image_class")
    if _integer(image_class) and image_class == 1:
        background = accepted(sources.get("background"), "Background", "background")
        if background is not None and sources.get("background_id") != background.get("id"):
            problem("SOURCE_BACKGROUND_ID", "background_id differs from accepted background.")
        donors = sources.get("donors", {})
        if not isinstance(donors, dict):
            donors = {}
            problem("SOURCE_DONORS", "Positive donor summaries must be a dictionary.")
        included = []
        fgd_ids = []
        for factor in FACTORS:
            record = factors.get(factor, {})
            if factor == "C" and isinstance(record, dict) and record.get("donor_id") is None:
                if factor in donors or not all(exact_score(v, 0) for v in (record.get("score"), record.get("source_score"), values.get(factor))) or record.get("source_mask_pixels") != 0 or record.get("visible_pixels") != 0:
                    problem("SOURCE_ABSENT_C", "Omitted C must have no source donor and all score/pixel values zero.")
                continue
            included.append(factor)
            row = accepted(donors.get(factor), "Frozen", factor + " donor")
            if row is not None:
                factor_matches(factor, row)
                if factor in ("F", "G", "D"):
                    fgd_ids.append(row.get("id"))
        if set(donors) != set(included):
            problem("SOURCE_DONOR_KEYS", "Donor summaries must exactly match included factors.")
        if len(fgd_ids) != 3 or len(set(fgd_ids)) != 3:
            problem("SOURCE_FGD_NOT_DISTINCT", "Actual accepted F/G/D originals must be three distinct donors.")
        if scores.get("label_policy") != "donor_factor_score_inheritance":
            problem("SOURCE_LABEL_POLICY", "Positive labels require donor factor score inheritance.")
        if all(_finite_number(values.get(f)) for f in FACTORS):
            combined = math.fsum(WEIGHTS[f] * values[f] for f in FACTORS)
            if not (_finite_number(scores.get("weighted_sum")) and _close(scores["weighted_sum"], combined)
                    and _finite_number(scores.get("weighted_sum_normalized_by_fixed_maximum"))
                    and _close(scores["weighted_sum_normalized_by_fixed_maximum"], combined / WEIGHTED_MAXIMUM)):
                problem("SOURCE_COMBINED_SCORE", "Positive combined score must use the unchanged fixed weights.")
    elif _integer(image_class) and image_class == 0:
        row = accepted(sources.get("negative"), "negative", "negative original")
        if row is not None:
            if sources.get("negative_id") != row.get("id"):
                problem("SOURCE_NEGATIVE_ID", "negative_id differs from accepted negative original.")
            for factor in FACTORS:
                factor_matches(factor, row)
            for name in ("weighted_sum", "weighted_sum_normalized_by_fixed_maximum"):
                if not exact_score(scores.get(name), row.get("combined_score", {}).get(name)):
                    problem("SOURCE_NEGATIVE_COMBINED_SCORE", name + " must be inherited exactly from the negative original.")
            if not exact_score(values.get("C"), 0) or row.get("source_metadata", {}).get("factor_authority", {}).get("C", {}).get("user_image_level_presence") is not False:
                problem("SOURCE_NEGATIVE_C_AUTHORITY", "Negative C=0 must retain the accepted explicit absence authority.")
        if scores.get("label_policy") != "negative_original_score_inheritance":
            problem("SOURCE_LABEL_POLICY", "Negative labels require original score inheritance.")
    else:
        problem("SOURCE_IMAGE_CLASS", "image_class must be integer 0 or 1.")
    if metadata.get("gap_completion") is not None or gap_completion is not None or metadata.get("gap_completion_policy") is not None:
        gap_result = _gap_completion_checks(metadata,output_image,None,_expected_circle(),gap_pre_fill_masks,
            gap_completion,gap_pre_fill_valid,gap_source_flat_indices)
        issues.extend(gap_result["issues"])
        if gap_result["active"]:
            issues.extend(_gap_source_surface_checks(metadata,source_rows,source_masks,source_rois,
                gap_pre_fill_valid,gap_pre_fill_masks))
    return {"status": "FAIL" if issues else "PASS", "issues": issues,
            "checked_sources": sorted(set(checked)),
            "source_rows_require_verified_loader": True,
            "source_metadata_pins_preserve_full_scoring_provenance": not issues}


def _is_companion_sample(metadata):
    """Negative originals keep the established joint-surface contract."""
    if not isinstance(metadata, dict) or metadata.get("image_class") != 1:
        return False
    scores = metadata.get("scores")
    policy = scores.get("label_policy") if isinstance(scores, dict) else None
    return ("contributions" in metadata
            or str(metadata.get("schema", "")).endswith(".v2")
            or policy not in (None, "donor_factor_score_inheritance"))


def _contribution_records(metadata, problem):
    records = metadata.get("contributions")
    if not isinstance(records, list):
        problem("CONTRIBUTIONS_FORMAT", "Positive v2 metadata requires a contribution list.")
        return {}, {}
    by_id, patches = {}, {}
    for record in records:
        if not isinstance(record, dict):
            problem("CONTRIBUTION_FORMAT", "Each contribution must be a dictionary.")
            continue
        cid, patch, factor = record.get("contribution_id"), record.get("patch_id"), record.get("factor")
        if (patch not in FACTORS or factor not in FACTORS or cid != patch + "__" + factor
                or record.get("primary_factor") != patch):
            problem("CONTRIBUTION_IDENTITY", "Contribution identity must be primaryFactor__factor with a matching patch id.")
            continue
        if cid in by_id:
            problem("DUPLICATE_CONTRIBUTION", "A patch may contribute each factor at most once.", factor)
            continue
        if record.get("role") != ("primary" if patch == factor else "companion"):
            problem("CONTRIBUTION_ROLE", "Contribution role does not match its primary factor.", factor)
        by_id[cid] = record
        patches.setdefault(patch, []).append(record)
    if not {"F", "G", "D"}.issubset(patches):
        problem("MISSING_PRIMARY_PATCH", "Positive samples require F, G, and D primary patches.")
    for patch, group in patches.items():
        if patch + "__" + patch not in by_id:
            problem("MISSING_PRIMARY_CONTRIBUTION", "Each patch must contain its primary contribution.", patch)
        keys = {r.get("donor_key") for r in group if isinstance(r.get("donor_key"), str)}
        ids = {r.get("donor_id") for r in group if isinstance(r.get("donor_id"), str)}
        if len(keys) != 1 or len(ids) != 1 or any(not isinstance(r.get("donor_key"), str) or not isinstance(r.get("donor_id"), str) for r in group):
            problem("PATCH_DONOR_MISMATCH", "Every contribution in one patch must share one accepted donor.", patch)
    fgd = [by_id.get(f + "__" + f, {}).get("donor_key") for f in ("F", "G", "D")]
    if any(not isinstance(key, str) or not key for key in fgd) or len(set(fgd)) != 3:
        problem("FGD_DONORS_NOT_DISTINCT", "F/G/D primary patches must use three different source originals.")
    factor_metadata = metadata.get("factors", {})
    if not isinstance(factor_metadata, dict) or set(factor_metadata) != set(FACTORS):
        problem("FACTOR_METADATA_KEYS", "Metadata factors must contain exactly C/F/G/D aggregates.")
        factor_metadata = {}
    for factor in FACTORS:
        aggregate = factor_metadata.get(factor, {})
        expected = [r for r in records if isinstance(r, dict) and r.get("factor") == factor]
        if not isinstance(aggregate, dict) or aggregate.get("contributions") != expected:
            problem("AGGREGATE_CONTRIBUTIONS", "Factor contributions must equal the factor-filtered top-level list in order.", factor)
    return by_id, patches


def _validate_companion_sample(image, masks, roi, metadata, *, contribution_masks, primary_core_masks,
                                synthetic_extensions, extension_masks, extension_source_flat_indices,
                                gap_completion, gap_pre_fill_valid, gap_source_flat_indices, gap_pre_fill_masks):
    issues, geometry, valid_masks = _raster_checks(image, masks, roi)

    def problem(code, message, factor=None):
        item = {"code": code, "message": message}
        if factor is not None:
            item["factor"] = factor
        issues.append(item)

    if not isinstance(metadata.get("id"), str) or not metadata["id"]:
        problem("SAMPLE_ID", "Metadata requires a nonempty sample id.")
    if not isinstance(metadata.get("schema"), str) or not metadata["schema"]:
        problem("SCHEMA", "Metadata requires a nonempty schema.")
    if not (_integer(metadata.get("image_class")) and metadata["image_class"] == 1):
        problem("IMAGE_CLASS", "Companion synthesis requires integer image_class=1.")
    requested_c = metadata.get("C_requested")
    if not isinstance(requested_c, bool):
        problem("C_REQUEST_FORMAT", "Positive component-preserving synthesis requires explicit Boolean C_requested.")
    elif "C" in valid_masks:
        c_pixels = int(valid_masks["C"].sum())
        score_block = metadata.get("scores", {})
        score_block = score_block if isinstance(score_block, dict) else {}
        c_value = score_block.get("factor_scores", {})
        c_value = c_value.get("C") if isinstance(c_value, dict) else None
        if requested_c and c_pixels == 0:
            problem("REQUESTED_C_MISSING", "C_requested=true requires actual nonempty final C support.")
        if not requested_c and (c_pixels != 0 or not _finite_number(c_value) or c_value != 0):
            problem("UNREQUESTED_C_PRESENT", "C_requested=false requires an empty final C mask and C score exactly0.")
    by_id, patches = _contribution_records(metadata, problem)
    if not isinstance(contribution_masks, Mapping) or set(contribution_masks) != set(by_id):
        problem("CONTRIBUTION_MASK_KEYS", "Native output contribution masks are required for exactly the declared contribution ids.")
        contribution_masks = contribution_masks if isinstance(contribution_masks, Mapping) else {}
    if not isinstance(primary_core_masks, Mapping) or set(primary_core_masks) != set(patches):
        problem("PRIMARY_CORE_MASK_KEYS", "Output component-bundle patch-union masks are required for exactly the declared primary patch ids.")
        primary_core_masks = primary_core_masks if isinstance(primary_core_masks, Mapping) else {}
    cores, outputs = {}, {}
    for name, inputs, valid, code in (("contribution", contribution_masks, outputs, "CONTRIBUTION_MASK_FORMAT"),
                                      ("primary core", primary_core_masks, cores, "PRIMARY_CORE_MASK_FORMAT")):
        for key, mask in inputs.items():
            if not (isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == (SIZE, SIZE)):
                problem(code, name + " masks must be Boolean 2048x2048 arrays.")
                continue
            valid[key] = mask
            if not np.any(mask):
                problem("EMPTY_CONTRIBUTION" if name == "contribution" else "EMPTY_PRIMARY_CORE", name + " masks must be nonempty.")
            if np.any(mask & ~_expected_circle()):
                problem("CONTRIBUTION_OUTSIDE_ROI", name + " mask has pixels outside the exact circle.")
    occupancy = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for core in cores.values():
        occupancy += core
    geometry["primary_core_overlap_pixels"] = int(np.count_nonzero(occupancy > 1))
    if np.any(occupancy > 1):
        problem("PRIMARY_CORE_OVERLAP", "Different donor patch unions must not overlap.")
    geometry["contributions"] = {}
    for cid, record in by_id.items():
        factor, patch = record["factor"], record["patch_id"]
        mask, core = outputs.get(cid), cores.get(patch)
        count = int(np.count_nonzero(mask)) if mask is not None else None
        if mask is not None and core is not None:
            if np.any(mask & ~core):
                problem("COMPANION_OUTSIDE_CORE", "Each selected complete-component contribution must stay inside its own donor patch union.", factor)
        if not _integer(record.get("visible_pixels")) or count is not None and record["visible_pixels"] != count:
            problem("CONTRIBUTION_VISIBLE_PIXELS", "Contribution visible count does not match the actual mask.", factor)
        native = record.get("source_selected_pixels")
        full = record.get("source_full_mask_pixels")
        if not (_integer(native) and native > 0 and _integer(full) and native <= full):
            problem("CONTRIBUTION_NATIVE_COUNTS", "Selected component support/full factor counts must be positive integers with selected <= full.", factor)
        elif not (_finite_number(record.get("copied_native_fraction")) and _close(record["copied_native_fraction"], native/full)):
            problem("COPIED_NATIVE_FRACTION", "Copied fraction must equal the selected complete-component pixels divided by all source factor pixels.", factor)
        if factor == patch and native != full:
            problem("PRIMARY_NATIVE_SUPPORT_INCOMPLETE", "Primary contribution must preserve the entire original primary factor support.", factor)
        scale = _scale(record.get("scale"))
        actual = _scale(record.get("scale_xy", record.get("scale")))
        if scale is None or actual is None:
            problem("CONTRIBUTION_SCALE", "Contributions require valid nominal and actual XY scales.", factor)
        else:
            unit = all(_close(v, 1) for v in (*scale, *actual))
            fine = _fine_D_rasterization(record) is not None
            if fine and (factor != "D" or patch != "D" or any(r["factor"] != "D" for r in patches.get(patch, []))):
                problem("FINE_D_HAS_COMPANIONS", "Fine affine transforms are permitted only for a D-only primary bundle.", factor)
            if fine and not _placement_resize_evidence(record, scale, actual):
                problem("D_FINE_AFFINE_METADATA", "Fine D inverse sampling, similarity matrix and full transformed crop must agree.", factor)
            if factor in ("C", "F", "G") and not unit:
                problem("FORBIDDEN_FACTOR_SCALING", "Every C/F/G contribution must preserve native scale1.", factor)
            if unit and not fine and count is not None and _integer(native) and count != native:
                problem("CONTRIBUTION_PIXEL_LOSS", "Unit-scale contributions must preserve every selected native pixel.", factor)
            if not unit and factor == "D":
                placement = record.get("placement", {})
                if patch != "D" or record.get("role") != "primary":
                    problem("COMPANION_D_SCALING", "Only a primary D patch may be resized.", factor)
                if any(r["factor"] != "D" for r in patches.get(patch, [])):
                    problem("RESIZED_D_HAS_COMPANIONS", "A resized D patch may not carry any C/F/G companion pixels.", factor)
                if not isinstance(placement, dict) or placement.get("edge_fit") is not True:
                    problem("D_SCALE_WITHOUT_EDGE_FIT", "D resizing requires explicit boundary-fit provenance.", factor)
                if not (_close(scale[0], scale[1]) and _placement_resize_evidence(record, scale, actual)):
                    problem("D_RESIZE_METADATA", "D must use one isotropic scale with independently consistent integer dimensions.", factor)
        if factor == "D" and mask is not None and not np.any(mask & _circle_boundary_band()):
            problem("D_NOT_AT_CIRCLE_EDGE", "Every D contribution must actually touch the circle's inner32px band.", factor)
        if factor == "D" and _requires_D_anchor_validation(metadata, record):
            for issue in _D_anchor_claim_issues(record):
                problem(issue["code"], issue["message"], factor)
        if mask is not None:
            _, n = ndimage.label(mask, np.ones((3, 3), dtype=np.uint8))
            geometry["contributions"][cid] = {"visible_pixels": count, "connected_components_8": int(n),
                "area_ratio_to_ROI": count / int(_expected_circle().sum())}
    for patch, group in patches.items():
        patch_union = np.zeros((SIZE, SIZE), dtype=bool)
        for record in group:
            contribution = outputs.get(record["contribution_id"])
            if contribution is not None:
                patch_union |= contribution
        if patch in cores and not np.array_equal(cores[patch], patch_union):
            problem("PATCH_CORE_UNION", "Patch core must equal the exact union of all selected complete-component contribution masks.", patch)
        base = group[0]
        for record in group[1:]:
            if any(record.get(k) != base.get(k) for k in ("scale", "scale_xy", "placement")):
                problem("PATCH_TRANSFORM_MISMATCH", "All contributions in a patch must share the same exact placement and scale.", patch)
    extension_result = _D_extension_checks(metadata, by_id, outputs, image,
        synthetic_extensions, extension_masks, extension_source_flat_indices)
    issues.extend(extension_result["issues"])
    geometry["synthetic_D_extensions"] = extension_result["measurements"]
    prefill = _prefill_factor_union(by_id, outputs, extension_result["union"])
    gap_result = _gap_completion_checks(metadata,image,valid_masks,roi,prefill,
        gap_completion,gap_pre_fill_valid,gap_source_flat_indices,saved_prefill=gap_pre_fill_masks)
    issues.extend(gap_result["issues"])
    if gap_result["active"]:geometry["gap_completion"] = gap_result["measurements"]
    factor_metadata = metadata.get("factors", {})
    factor_metadata = factor_metadata if isinstance(factor_metadata, dict) else {}
    for factor in FACTORS:
        expected = np.zeros((SIZE, SIZE), dtype=bool)
        selected = 0
        for cid, record in by_id.items():
            if record["factor"] == factor:
                if cid in outputs:
                    expected |= outputs[cid]
                if _integer(record.get("source_selected_pixels")):
                    selected += record["source_selected_pixels"]
        if factor == "D":
            expected |= extension_result["union"]
        if gap_result["active"] and factor in gap_result["masks"]:
            expected = gap_result["masks"][factor]
        if factor in valid_masks and not np.array_equal(expected, valid_masks[factor]):
            problem("FACTOR_CONTRIBUTION_UNION", "Final factor mask must exactly equal its contribution-mask union.", factor)
        aggregate = factor_metadata.get(factor, {})
        aggregate = aggregate if isinstance(aggregate, dict) else {}
        if extension_result["records"] and factor == "D" and aggregate.get("synthetic_extension_pixels") != int(extension_result["union"].sum()):
            problem("D_EXTENSION_AGGREGATE_COUNT", "D aggregate must separately record new synthetic extension pixels without increasing native selected counts.", factor)
        if aggregate.get("visible_pixels") != int(expected.sum()) or not _integer(aggregate.get("visible_pixels")):
            problem("VISIBLE_PIXEL_COUNT", "Aggregate visible count must match the contribution union.", factor)
        if not _integer(aggregate.get("source_selected_pixels")) or aggregate["source_selected_pixels"] != selected:
            problem("AGGREGATE_NATIVE_COUNT", "Aggregate source-selected count must sum its contributions.", factor)
    geometry_status = "FAIL" if issues else "PASS"
    score_issues = _companion_score_checks(metadata, masks=valid_masks, roi=roi)
    issues.extend(score_issues)
    return {"status": "FAIL" if issues else "PASS", "geometry_status": geometry_status,
            "score_status": "FAIL" if score_issues else "PASS", "issues": issues, "geometry": geometry}


def _validate_companion_sources(metadata, source_rows, *, source_masks, native_selection_masks, contribution_masks, source_rois, scoring_contract, scoring_contract_ref,
                                synthetic_extensions, extension_masks, extension_source_flat_indices, output_image,
                                gap_completion, gap_pre_fill_valid, gap_source_flat_indices, gap_pre_fill_masks):
    issues, checked, measurements, component_jobs = [], set(), {}, []

    def problem(code, message, factor=None):
        item = {"code": code, "message": message}
        if factor is not None:
            item["factor"] = factor
        issues.append(item)

    by_id, patches = _contribution_records(metadata, problem)
    if not isinstance(source_rows, Mapping) or not isinstance(source_masks, Mapping):
        problem("SOURCE_MASK_BINDING_REQUIRED", "Verified source rows and all native source-factor masks are required for v2 fraction checks.")
        source_rows = source_rows if isinstance(source_rows, Mapping) else {}
        source_masks = source_masks if isinstance(source_masks, Mapping) else {}
    if not isinstance(contribution_masks, Mapping) or set(contribution_masks) != set(by_id):
        problem("SOURCE_OUTPUT_MASK_BINDING_REQUIRED", "Output contribution masks are required for exact independent source-transform reconstruction.")
        contribution_masks = contribution_masks if isinstance(contribution_masks, Mapping) else {}
    source = metadata.get("source", {})
    source = source if isinstance(source, dict) else {}

    def accepted(summary, collection, role):
        if not isinstance(summary, dict) or not isinstance(summary.get("key"), str):
            problem("SOURCE_SUMMARY", role + " requires an accepted key and raw references.")
            return None
        key = summary["key"]
        row = source_rows.get(key)
        if not isinstance(row, dict):
            problem("SOURCE_NOT_ACCEPTED", role + " is not in accepted source rows.")
            return None
        if key != collection + "/" + str(row.get("id")) or row.get("collection") != collection:
            problem("SOURCE_COLLECTION", role + " has the wrong source collection.")
        if any(summary.get(k) != row.get(k) for k in ("id", "collection")):
            problem("SOURCE_IDENTITY", role + " identity differs from accepted source.")
        for dest, src in (("original_ref", "original_ref"), ("ROI_ref", "ROI_ref"), ("metadata_ref", "portable_metadata_ref")):
            if not isinstance(row.get(src), dict) or summary.get(dest) != row[src]:
                problem("SOURCE_SUMMARY_REF", role + " " + dest + " is not the accepted raw reference.")
        if summary.get("original_sha256") != row.get("original_ref", {}).get("sha256"):
            problem("SOURCE_ORIGINAL_HASH", role + " original image hash differs from accepted source.")
        checked.add(key)
        return row

    background = accepted(source.get("background"), "Background", "background")
    if background is not None and source.get("background_id") != background.get("id"):
        problem("SOURCE_BACKGROUND_ID", "Background id differs from its accepted source.")
    donors = source.get("donors", {})
    if not isinstance(donors, dict) or set(donors) != set(patches):
        problem("SOURCE_DONOR_KEYS", "Source donors must exactly match primary patch ids.")
        donors = donors if isinstance(donors, dict) else {}
    if native_selection_masks is not None and (not isinstance(native_selection_masks, Mapping) or set(native_selection_masks) != set(by_id)):
        problem("NATIVE_SELECTION_KEYS", "Provided native selections must exactly match contribution ids.")
        native_selection_masks = native_selection_masks if isinstance(native_selection_masks, Mapping) else {}
    for patch, group in patches.items():
        summary = donors.get(patch)
        row = accepted(summary, "Frozen", patch + " donor")
        if row is None:
            continue
        key = summary["key"]
        native = {}
        for factor in FACTORS:
            mask = source_masks.get((key, factor))
            if not (isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.ndim == 2):
                problem("SOURCE_NATIVE_MASK_FORMAT", "Every accepted donor requires all four Boolean native factor masks.", factor)
                continue
            if "native_shape_hw" in row and list(mask.shape) != list(row["native_shape_hw"]):
                problem("SOURCE_NATIVE_MASK_SHAPE", "Native source mask shape differs from accepted image dimensions.", factor)
            native[factor] = mask
        if len(native) != 4 or len({m.shape for m in native.values()}) != 1:
            problem("SOURCE_NATIVE_MASK_SHAPE", "All masks of a donor must share one native shape.", patch)
            continue
        selected_masks, selected_component_ids = _source_component_closure(native, patch)
        expected_factors = {f for f in FACTORS if np.any(selected_masks[f])}
        if {r["factor"] for r in group} != expected_factors:
            problem("SOURCE_COMPONENT_CLOSURE", "Included factors must exactly match recursive overlap of whole8-connected source components seeded by the complete primary mask.", patch)
        for record in group:
            cid, factor = record["contribution_id"], record["factor"]
            selection = selected_masks[factor]
            full, selected = int(native[factor].sum()), int(selection.sum())
            component_jobs.append((record, row, native[factor], selection))
            measurements[cid] = {"source_full_mask_pixels": full, "source_selected_pixels": selected,
                "copied_native_fraction": selected / full if full else None,
                "source_component_ids": selected_component_ids[factor]}
            if "selected_factor_component_ids" in record and record["selected_factor_component_ids"] != selected_component_ids[factor]:
                problem("SOURCE_COMPONENT_IDS", "Declared selected factor component IDs differ from native overlap closure.", factor)
            if "source_factor_component_count" in record:
                full_component_count = int(ndimage.label(native[factor], np.ones((3, 3), np.uint8))[1])
                if not _integer(record["source_factor_component_count"]) or record["source_factor_component_count"] != full_component_count:
                    problem("SOURCE_COMPONENT_COUNT", "Declared full factor component count differs from the native source mask.", factor)
            if record.get("donor_key") != key or record.get("donor_id") != row.get("id"):
                problem("SOURCE_DONOR_ID", "Contribution donor identity differs from the accepted patch source.", factor)
            if not _integer(record.get("source_full_mask_pixels")) or record["source_full_mask_pixels"] != full or not _integer(record.get("source_selected_pixels")) or record["source_selected_pixels"] != selected or selected == 0:
                problem("SOURCE_NATIVE_COUNTS_MISMATCH", "Declared selected/full counts must match the independently computed whole-component overlap closure and full native mask.", factor)
            if full == 0 or not (_finite_number(record.get("copied_native_fraction")) and _close(record["copied_native_fraction"], selected / full)):
                problem("SOURCE_NATIVE_FRACTION_MISMATCH", "Declared copied fraction differs from independently measured native mask pixels.", factor)
            if native_selection_masks is not None:
                candidate = native_selection_masks.get(cid)
                if not (isinstance(candidate, np.ndarray) and candidate.dtype == np.bool_ and np.array_equal(candidate, selection)):
                    problem("SOURCE_NATIVE_SELECTION_MISMATCH", "Stored native selection must contain exactly the complete source components reached by recursive overlap; unrelated components must be absent.", factor)
            output = contribution_masks.get(cid)
            if not (isinstance(output, np.ndarray) and output.dtype == np.bool_ and output.shape == (SIZE, SIZE)):
                problem("SOURCE_OUTPUT_MASK_FORMAT", "Contribution output mask must be Boolean 2048x2048 for source binding.", factor)
            else:
                try:
                    reconstructed = _reconstruct_selected_factor(selection, record)
                except (ValueError, TypeError, OverflowError) as error:
                    problem("SOURCE_TRANSFORM_METADATA", str(error), factor)
                else:
                    if not np.array_equal(output, reconstructed):
                        problem("SOURCE_TRANSFORMED_MASK_MISMATCH", "Output contribution mask differs from the selected complete native components transformed using recorded crop, resize, rotation, reflection, and translation.", factor)
                    measurements[cid]["transformed_source_pixel_count"] = int(reconstructed.sum())
                    measurements[cid]["output_matches_reconstructed_source"] = bool(np.array_equal(output, reconstructed))
                    nominal = _scale(record.get("scale"))
                    if factor == "D" and nominal is not None and (not all(_close(v, 1) for v in nominal) or _fine_D_rasterization(record) is not None):
                        survival = _selected_component_resize_survival(selection, record)
                        measurements[cid]["native_component_resize_survival"] = survival
                        if survival["lost_component_ids"]:
                            problem("D_NATIVE_COMPONENT_LOST_BY_RESIZE", "D boundary-fit resize removed one or more whole selected native components.", factor)
                    if factor == "D" and _requires_D_anchor_validation(metadata, record):
                        source_roi = source_rois.get(key) if isinstance(source_rois, Mapping) else None
                        anchor_check = _D_source_anchor_check(source_roi, selection, record)
                        measurements[cid]["source_ROI_boundary_anchor_validation"] = anchor_check
                        for issue in anchor_check["issues"]:
                            problem(issue["code"], issue["message"], factor)
            primary = row.get("primary_scores", {})
            expected = primary.get("factor_scores", {}).get(factor)
            evidence = row.get("factor_score_evidence", {}).get(factor, {})
            if not (_finite_number(expected) and 0 <= expected <= 1 and primary.get("score_available", {}).get(factor) is True):
                problem("SOURCE_SCORE_UNAVAILABLE", "Source factor score must be an available accepted numeric score.", factor)
            elif not (_finite_number(record.get("source_score")) and record["source_score"] == expected and evidence.get("score") == expected):
                problem("SOURCE_SCORE_MISMATCH", "Contribution source score must equal the actual accepted source score and evidence score.", factor)
            refs = record.get("source_refs", {})
            refs = refs if isinstance(refs, dict) else {}
            if refs.get("metadata_ref") != row.get("portable_metadata_ref") or refs.get("score_evidence_mask_ref") != evidence.get("mask_ref"):
                problem("SOURCE_FACTOR_REFS", "Contribution metadata/evidence raw pins differ from accepted source.", factor)
            for name in ("original_ref", "ROI_ref"):
                if name in refs and refs[name] != row.get(name):
                    problem("SOURCE_FACTOR_REFS", "Contribution " + name + " differs from accepted source.", factor)
            if record.get("score_evidence_layer") != evidence.get("layer_type"):
                problem("SOURCE_EVIDENCE_LAYER", "Contribution score-evidence layer differs from accepted source.", factor)
            source_metadata = row.get("source_metadata", {})
            uncertainty = source_metadata.get("uncertainty_resolution", {}).get("resolved_factors", {}).get(factor)
            authority = source_metadata.get("factor_authority", {}).get(factor)
            if "uncertainty" not in record or record["uncertainty"] != uncertainty:
                problem("SOURCE_UNCERTAINTY_CHANGED", "Contribution must preserve its accepted uncertainty value, including null.", factor)
            if "source_factor_authority" not in record or record["source_factor_authority"] != authority:
                problem("SOURCE_AUTHORITY_CHANGED", "Contribution must preserve its accepted factor authority, including null.", factor)
    extension_result = _D_extension_checks(metadata, by_id, contribution_masks, output_image,
        synthetic_extensions, extension_masks, extension_source_flat_indices)
    issues.extend(extension_result["issues"])
    prefill = _prefill_factor_union(by_id, contribution_masks, extension_result["union"])
    gap_result = _gap_completion_checks(metadata,output_image,None,_expected_circle(),prefill,
        gap_completion,gap_pre_fill_valid,gap_source_flat_indices,saved_prefill=gap_pre_fill_masks)
    issues.extend(gap_result["issues"])
    if gap_result["active"]:
        issues.extend(_gap_source_surface_checks(metadata,source_rows,source_masks,source_rois,
            gap_pre_fill_valid,prefill))
    source_status = "FAIL" if issues else "PASS"
    component_result = _selected_component_score_checks(component_jobs, by_id, source_rois,
        scoring_contract, scoring_contract_ref)
    issues.extend(component_result["issues"])
    declared_scores = metadata.get("scores", {})
    final_policy = isinstance(declared_scores, dict) and declared_scores.get("aggregation_policy") == "final_visible_mask_source_confidence_v1"
    if final_policy:
        if source_status != "PASS" or component_result["status"] != "PASS":
            score_issues = [{"code": "FINAL_SCORE_SOURCE_PREREQUISITE", "message": "Source geometry and selected-component source-score evidence must pass before final confidence reconstruction can be accepted."}]
        else:
            score_issues = _final_source_score_checks(metadata, source_rows, source_masks,
                source_rois, contribution_masks, scoring_contract,
                extension_result["records"], extension_masks, extension_source_flat_indices,
                gap_completion=gap_result.get("completion") if gap_result["active"] else None,
                gap_pre_fill_valid=gap_pre_fill_valid,
                gap_source_flat_indices=gap_source_flat_indices, gap_pre_fill_masks=gap_pre_fill_masks)
    else:
        score_issues = _companion_score_checks(metadata)
    issues.extend(score_issues)
    return {"status": "FAIL" if issues else "PASS", "source_geometry_status": source_status,
            "component_score_status": component_result["status"],
            "component_score_measurements": component_result["measurements"],
            "score_status": "FAIL" if score_issues else "PASS", "issues": issues,
            "checked_sources": sorted(checked), "source_measurements": measurements,
            "synthetic_extension_measurements": extension_result["measurements"],
            "gap_completion_measurements":gap_result["measurements"],
            "source_rows_require_verified_loader": True,
            "source_ROIs_and_scoring_contract_require_verified_loader": True,
            "component_score_recomputation_uses_shared_versioned_formula_implementation": True,
            "source_metadata_pins_preserve_full_scoring_provenance": source_status == "PASS"}


def _reconstruct_selected_factor(native, record):
    """Rebuild selected native component support without synthesis imports.

    Nearest-neighbour resizing reproduces the backend's float64 pixel-centre
    coordinate accumulation, including integer-boundary tie behaviour. Selection
    is independently checked upstream; all selected components survive.
    """
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    placement = record.get("placement")
    require(isinstance(placement, dict), "Missing contribution placement dictionary.")
    transform = placement.get("transform")
    require(isinstance(transform, dict), "Missing source-to-output transform dictionary.")
    box = transform.get("original_bbox_xyxy")
    require(isinstance(box, (list, tuple)) and len(box) == 4 and all(_integer(v) for v in box),
            "Source crop box must contain four nonnegative integer coordinates.")
    x0, y0, x1, y1 = box
    require(0 <= x0 < x1 <= native.shape[1] and 0 <= y0 < y1 <= native.shape[0],
            "Source crop box must lie within the original mask frame.")
    require(transform.get("native_shape_hw") == list(native.shape), "Transform original shape differs from the actual native mask.")
    crop = native[y0:y1, x0:x1]
    require(int(crop.sum()) == int(native.sum()) and np.any(crop),
            "The crop omitted part or all of the selected complete component support.")
    require(transform.get("source_crop_shape_hw") == list(crop.shape), "Transform crop shape does not match the original crop box.")
    if _fine_D_rasterization(record) is not None:
        raster = _fine_D_render_crop(crop.astype(np.int32), record) > 0
        origin = transform["origin_xy"]
        yy, xx = np.nonzero(raster)
        yy, xx = yy + origin[1], xx + origin[0]
        require(len(xx) > 0 and np.all((xx >= 0) & (xx < SIZE) & (yy >= 0) & (yy < SIZE)),
                "Fine D transform clips selected source support or removes every pixel.")
        output = np.zeros((SIZE, SIZE), dtype=bool)
        output[yy, xx] = True
        require(not np.any(output & ~_expected_circle()), "Fine D transform puts selected source pixels outside the output ROI.")
        return output
    scale = _scale(record.get("scale"))
    actual = _scale(record.get("scale_xy"))
    require(scale is not None and actual is not None and _close(scale[0], scale[1]),
            "Source transform requires uniform nominal scale and finite actual XY scale.")
    source_h, source_w = crop.shape
    target_w, target_h = max(1, round(source_w * scale[0])), max(1, round(source_h * scale[0]))
    require(target_w <= 4 * SIZE and target_h <= 4 * SIZE, "Transformed crop dimensions exceed the bounded verifier allocation.")
    sx, sy = target_w / source_w, target_h / source_h
    require(_close(actual[0], sx) and _close(actual[1], sy), "Recorded actual XY scale does not match integer resize dimensions.")
    col = _nearest_axis_indices(source_w, target_w)
    row = _nearest_axis_indices(source_h, target_h)
    raster = crop[row[:, None], col[None, :]]
    resize_matrix = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
    rotation = transform.get("rotation_degrees_ccw")
    require(_integer(rotation) and rotation in (0, 90, 180, 270), "Only rigid quarter-turn rotations are valid.")
    flip = transform.get("flip_lr")
    require(isinstance(flip, bool), "Transform flip_lr must be Boolean.")
    matrices = (
        np.eye(3),
        np.array([[0, 1, 0], [-1, 0, target_w - 1], [0, 0, 1.0]]),
        np.array([[-1, 0, target_w - 1], [0, -1, target_h - 1], [0, 0, 1.0]]),
        np.array([[0, -1, target_h - 1], [1, 0, 0], [0, 0, 1.0]]))
    raster = np.rot90(raster, rotation // 90)
    affine = matrices[rotation // 90] @ resize_matrix
    if flip:
        raster = np.fliplr(raster)
        affine = np.array([[-1, 0, raster.shape[1] - 1], [0, 1, 0], [0, 0, 1.0]]) @ affine
    require(transform.get("transformed_crop_shape_hw") == list(raster.shape), "Transformed crop shape differs from reconstructed resize/rotation.")
    origin = transform.get("origin_xy")
    require(isinstance(origin, (list, tuple)) and len(origin) == 2
            and all(isinstance(v, Integral) and not isinstance(v, (bool, np.bool_)) for v in origin),
            "Translation origin must be two integer output coordinates.")
    affine = np.array([[1, 0, origin[0]], [0, 1, origin[1]], [0, 0, 1.0]]) @ affine
    native_affine = affine @ np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    for key, expected in (("source_crop_to_output_affine", affine), ("source_native_to_output_affine", native_affine)):
        try:
            declared = np.asarray(transform.get(key), dtype=np.float64)
        except (ValueError, TypeError):
            raise ValueError(key + " must be a finite 3x3 matrix.") from None
        require(declared.shape == (3, 3) and np.isfinite(declared).all() and np.allclose(declared, expected, rtol=1e-12, atol=1e-12),
                key + " disagrees with independently reconstructed crop/scale/rotation/translation.")
    yy, xx = np.nonzero(raster)
    yy, xx = yy + origin[1], xx + origin[0]
    require(len(xx) > 0 and np.all((xx >= 0) & (xx < SIZE) & (yy >= 0) & (yy < SIZE)),
            "Source transform loses factor support outside the output canvas or removes all pixels.")
    output = np.zeros((SIZE, SIZE), dtype=bool)
    output[yy, xx] = True
    require(not np.any(output & ~_expected_circle()), "Source transform places factor pixels outside the canonical ROI.")
    return output


def _fine_D_rasterization(record):
    placement = record.get("placement", {})
    transform = placement.get("transform", {}) if isinstance(placement, dict) else {}
    return transform.get("rasterization") if isinstance(transform, dict) else None


def _fine_D_parameters(record):
    """Derive and compare similarity/NN sampling without placement imports."""
    r = _fine_D_rasterization(record)
    if not isinstance(r, dict) or r.get("schema") != "eafd.D_similarity_Pillow_affine.v1":
        raise ValueError("Unsupported fine D rasterization schema")
    t = record["placement"]["transform"]
    shape = t.get("source_crop_shape_hw")
    if not isinstance(shape, list) or len(shape) != 2 or not all(_integer(v) and v > 0 for v in shape):
        raise ValueError("Fine D requires an integer source crop shape")
    scale = r.get("uniform_scale"); degrees = r.get("rotation_degrees_clockwise_image")
    if not _finite_number(scale) or not 0 < scale <= 1.1 or not _finite_number(degrees):
        raise ValueError("Fine D similarity must use a finite angle and isotropic scale in(0,1.1]")
    if record.get("factor") not in (None, "D"):
        raise ValueError("Fine similarity sampling cannot transform C/F/G")
    nominal, actual = _scale(record.get("scale")), _scale(record.get("scale_xy"))
    if nominal is None or actual is None or any(not _close(v, scale) for v in (*nominal, *actual)):
        raise ValueError("Fine D nominal/XY scale must match the declared similarity")
    radians = math.radians(degrees)
    a = scale * np.array([[math.cos(radians), -math.sin(radians)], [math.sin(radians), math.cos(radians)]])
    a[np.abs(a) < 1e-12] = 0
    h, w = shape
    corners = np.array([[-.5, -.5], [w-.5, -.5], [-.5, h-.5], [w-.5, h-.5]]) @ a.T
    low = np.floor(corners.min(axis=0)-2).astype(int)
    high = np.ceil(corners.max(axis=0)+2).astype(int)
    out_shape = [int(high[1]-low[1]+1), int(high[0]-low[0]+1)]
    if any(v > SIZE*4 for v in out_shape):
        raise ValueError("Fine D transformed frame exceeds bounded allocation")
    matrix = np.eye(3); matrix[:2,:2] = a; matrix[:2,2] = -low
    inverse = np.linalg.inv(a)
    offset = inverse @ low + .5 - .5*inverse.sum(axis=1)
    coeff = np.array([inverse[0,0],inverse[0,1],offset[0],inverse[1,0],inverse[1,1],offset[1]])
    if (r.get("source_crop_shape_hw") != shape or r.get("output_shape_hw") != out_shape
            or t.get("transformed_crop_shape_hw") != out_shape
            or t.get("flip_lr") is not False or not _finite_number(t.get("rotation_degrees_ccw"))
            or not _close(t["rotation_degrees_ccw"], -degrees)
            or r.get("full_transformed_crop_canvas_retained") is not True
            or r.get("source_mask_fill_trim_or_warp") is not False):
        raise ValueError("Fine D shape, angle, full-canvas or source-preservation metadata is inconsistent")
    if r.get("mask_sampling") != "Pillow AFFINE NEAREST mode I; source and output pixel centers":
        raise ValueError("Fine D mask interpolation must be the declared integer-label NEAREST method")
    origin = t.get("origin_xy"); box = t.get("original_bbox_xyxy")
    if (not isinstance(origin, list) or len(origin) != 2 or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in origin)
            or not isinstance(box, list) or len(box) != 4 or not all(_integer(v) for v in box)):
        raise ValueError("Fine D origin and source box must be integer coordinates")
    translated = np.array([[1,0,origin[0]],[0,1,origin[1]],[0,0,1]]) @ matrix
    native = translated @ np.array([[1,0,-box[0]],[0,1,-box[1]],[0,0,1]])
    for value, expected in ((r.get("source_crop_to_view_affine"),matrix),
            (r.get("pillow_inverse_affine_coefficients"),coeff),
            (t.get("source_crop_to_output_affine"),translated),(t.get("source_native_to_output_affine"),native)):
        declared = np.asarray(value, dtype=float)
        if declared.shape != expected.shape or not np.isfinite(declared).all() or not np.allclose(declared,expected,rtol=1e-12,atol=1e-12):
            raise ValueError("Fine D matrix or Pillow inverse coefficients differ from independent similarity derivation")
    return out_shape, coeff


def _fine_D_render_crop(crop, record):
    """Use the specified raster backend after independent transform derivation."""
    from PIL import Image
    shape, coeff = _fine_D_parameters(record)
    if list(crop.shape) != record["placement"]["transform"]["source_crop_shape_hw"]:
        raise ValueError("Fine D source crop does not match its recorded dimensions")
    return np.asarray(Image.fromarray(crop.astype(np.int32)).transform((shape[1],shape[0]),
        Image.Transform.AFFINE,tuple(coeff),resample=Image.Resampling.NEAREST,fillcolor=0),dtype=np.int32)


def _prefill_factor_union(by_id, outputs, D_extension):
    masks = {f:np.zeros((SIZE,SIZE),bool) for f in FACTORS}
    for cid, record in by_id.items():
        mask = outputs.get(cid)
        if isinstance(mask,np.ndarray) and mask.dtype == bool and mask.shape == (SIZE,SIZE):
            masks[record["factor"]] |= mask
    masks["D"] |= D_extension
    return masks


def _gap_patch_replay(valid, roi, completion, sources):
    """Prove final quilt support, source locality, and exact translations.

    Native source-square eligibility is independent summed-area geometry.
    Source shortlist membership is checked, not optimal seam/MSE quality.
    Final row-runs are the exclusive surviving owners after gap-only rewriting.
    """
    issues=[]
    def problem(code,message):issues.append({"code":code,"message":message})
    policy=completion.get("patch_policy")
    if not _quilt_policy_valid(policy):
        problem("GAP_PATCH_POLICY","Unexpected nearest-local immutable quilt policy")
    missing=roi&~valid;targets=np.flatnonzero(missing);h,w=valid.shape
    edge=33;centers=None;eligible=0
    replay=np.full(valid.shape,-1,np.int32);claimed=np.zeros_like(valid)
    if len(targets):
        integral=np.pad(valid.astype(np.int64),((1,0),(1,0))).cumsum(axis=0).cumsum(axis=1)
        for candidate_edge in (33,17):
            if h<candidate_edge or w<candidate_edge:continue
            e=candidate_edge;half=e//2
            counts=integral[e:,e:]-integral[:-e,e:]-integral[e:,:-e]+integral[:-e,:-e]
            possible=counts==e*e
            if possible.any():
                edge=e;centers=np.zeros_like(valid);centers[half:h-half,half:w-half]=possible;break
        if centers is None:
            problem("GAP_PATCH_SOURCE_ELIGIBILITY","Nonempty gap requires a fully valid33 or17 source square")
            return issues,np.zeros(len(targets),np.float64)
        eligible=int(centers.sum());distances=ndimage.distance_transform_edt(~centers)
        distance_to_valid=ndimage.distance_transform_edt(~valid)
    half=edge//2;stride=half+1
    records=completion.get("patches")
    if not isinstance(records,list):
        problem("GAP_PATCH_PROVENANCE","Final patch records must be a list");records=[]
    previous_order=None;seen_centers=set()
    for index,record in enumerate(records):
        try:
            if not isinstance(record,dict) or record.get("patch_id")!=index or isinstance(record.get("patch_id"),bool):
                raise ValueError("Contiguous integer patch IDs required")
            target_box=record["target_bbox_xyxy"];source_box=record["source_bbox_xyxy"]
            if any(not isinstance(box,list) or len(box)!=4 or any(not isinstance(v,int) or isinstance(v,bool) for v in box) for box in (target_box,source_box)):
                raise ValueError("Target/source boxes must be integer xyxy squares")
            x0,y0,x1,y1=target_box;sx0,sy0,sx1,sy1=source_box
            if (x1-x0!=edge or y1-y0!=edge or sx1-sx0!=edge or sy1-sy0!=edge):
                raise ValueError("Both patch squares must retain the independently selected native edge")
            cy,cx=y0+half,x0+half;scy,scx=sy0+half,sx0+half
            if not(0<=cy<h and 0<=cx<w and cy%stride==0 and cx%stride==0) or (cy,cx) in seen_centers:
                raise ValueError("Target center must be unique on the declared original-origin grid")
            seen_centers.add((cy,cx))
            if centers is None or not(0<=sy0<sy1<=h and 0<=sx0<sx1<=w) or not valid[sy0:sy1,sx0:sx1].all():
                raise ValueError("Entire source square must be immutable pre-fill valid")
            order=(float(distance_to_valid[cy,cx]),cy,cx)
            if previous_order is not None and order<=previous_order:raise ValueError("Target patch traversal order differs from original-valid distance/y/x ordering")
            previous_order=order
            minimum=float(distances[cy,cx]);radius=minimum+16.;r=int(math.ceil(radius))
            ya,xa,yb,xb=max(0,cy-r),max(0,cx-r),min(h,cy+r+1),min(w,cx+r+1)
            yy,xx=np.nonzero(centers[ya:yb,xa:xb]);yy+=ya;xx+=xa
            squared=(yy-cy)**2+(xx-cx)**2;inside=squared<=radius*radius+1e-9
            yy,xx,squared=yy[inside],xx[inside],squared[inside]
            chosen_squared=(scy-cy)**2+(scx-cx)**2
            precedes=(squared<chosen_squared)|((squared==chosen_squared)&((yy<scy)|((yy==scy)&(xx<scx))))
            rank=int(np.count_nonzero(precedes))
            if chosen_squared>radius*radius+1e-9 or rank>=1024:
                problem("GAP_PATCH_SOURCE_LOCALITY","Chosen source must be in the nearest1024 eligible distance/y/x candidates within minimum distance+16")
            expected={"minimum_eligible_center_distance":minimum,"selected_center_distance":math.sqrt(chosen_squared),
                "candidate_count_local":len(yy),"candidate_count_evaluated":min(1024,len(yy))}
            for key,value in expected.items():
                if not _structured_evidence_matches(record.get(key),value):
                    problem("GAP_PATCH_PROVENANCE","Patch source-distance or shortlist count differs: "+key)
            runs=record.get("target_runs_y_x0_x1")
            if not isinstance(runs,list):raise ValueError("Final surviving row-runs required")
            copied=0;last=None
            for run in runs:
                if not isinstance(run,list) or len(run)!=3 or any(not isinstance(v,int) or isinstance(v,bool) for v in run):raise ValueError("Final row-runs must be integer [y,x0,x1)")
                y,lo,hi=run
                if not(0<=y<h and y0<=y<y1 and 0<=lo<hi<=w and x0<=lo<hi<=x1):raise ValueError("Final run outside target square/canvas")
                if last is not None and (y<last[0] or (y==last[0] and lo<=last[2])):raise ValueError("Final row-runs must be sorted, disjoint, and maximally merged")
                last=run
                if not missing[y,lo:hi].all() or claimed[y,lo:hi].any():raise ValueError("Final surviving runs must partition only original gap without overlaps")
                claimed[y,lo:hi]=True;xs=np.arange(lo,hi);ys=y+scy-cy
                replay[y,lo:hi]=ys*w+xs+scx-cx;copied+=hi-lo
            if record.get("final_surviving_pixels")!=copied or isinstance(record.get("final_surviving_pixels"),bool):raise ValueError("Surviving pixel count differs from final runs")
            initial=record.get("initial_pixels_assigned");energy=record.get("graph_cut_energy_integer")
            if not isinstance(initial,int) or isinstance(initial,bool) or not 0<initial<=edge*edge or copied>initial:
                raise ValueError("Initial assignment count is inconsistent with surviving support")
            if not isinstance(energy,int) or isinstance(energy,bool) or energy<0:raise ValueError("Graph-cut energy must be a nonnegative integer diagnostic")
        except (KeyError,ValueError,TypeError,IndexError,OverflowError) as error:
            problem("GAP_PATCH_PROVENANCE",str(error))
    if not np.array_equal(claimed,missing):problem("GAP_PATCH_PARTITION","Final surviving patch runs must cover every original gap pixel exactly once")
    if not np.array_equal(replay.ravel()[targets],sources):problem("GAP_PATCH_SOURCE_MAP","Final source map must exactly match surviving unscaled patch translations")
    expected={"patch_edge_pixels":edge,"patch_fallback_used":edge!=33,"eligible_source_patch_centers":eligible,"patch_count":len(records),
        "patch_overlap_pixels":half,"patch_stride_pixels":stride}
    for key,value in expected.items():
        if not _structured_evidence_matches(completion.get(key),value):problem("GAP_PATCH_PROVENANCE","Patch selection or record count differs: "+key)
    ty,tx=np.divmod(targets,w);sy,sx=np.divmod(sources.astype(np.int64),w)
    return issues,np.hypot(ty-sy,tx-sx)


def _quilt_policy_valid(policy):
    expected={'version': 'nearest_local_valid_patch_quilt_v1',
     'candidate_edges': [33, 17],
     'edge_selection': 'first_edge_with_any_fully_valid_source_square',
     'overlap_rule': 'half_edge_floor',
     'stride_rule': 'half_edge_floor_plus_one',
     'target_center_grid_origin_xy': [0, 0],
     'target_order': 'ascending_center_distance_to_original_valid_then_y_then_x',
     'source_policy': 'immutable_prefill_fully_valid_square',
     'locality': 'source_target_center_distance <= minimum_eligible_distance +16',
     'locality_allowance_pixels': 16,
     'max_spatially_nearest_candidates': 1024,
     'overlap_sample_pixels': 64,
     'full_overlap_finalists': 8,
     'source_candidate_tie': 'distance_then_y_then_x',
     'seam': 'integer_capacity_4neighbor_graph_cut',
     'capacity_formula': 'round(known_RGB_RMSE_i+known_RGB_RMSE_j+1)',
     'unknown_old_RGB_error': 0,
     'hard_capacity': '2*sum_undirected_neighbor_capacities+1',
     'hard_old': 'prefillvalid_or_outsideROI_or_alreadycovered_patch_border',
     'hard_new': 'uncovered_originalgap',
     'RGB_blending': False,
     'rescaling': False,
     'recursive_source_copy': False,
     'source_index_frame': 'immutable_pre_fill_output_pixel_centers',
     'limits': ['Heuristic source shortlist plus one binary seam cut, not joint globally optimal texture '
                'synthesis.',
                'Only final gap pixels can be overwritten; immutable valid sources and original labels are '
                'preserved.']}
    return policy == expected


def _gap_completion_checks(metadata, image, final_masks, roi, prefill, completion, valid, sources, *, saved_prefill=None):
    issues = []
    def problem(code, message):issues.append({"code":code,"message":message})
    declared = metadata.get("gap_completion") if isinstance(metadata,dict) else None
    if declared is None and completion is None:
        if isinstance(metadata.get("gap_completion_policy"),dict) and metadata["gap_completion_policy"].get("required") is True:
            problem("GAP_REQUIRED_OPERATION_MISSING", "Selected nearest completion requires operation provenance even when the gap is empty")
        if any(v is not None for v in (valid,sources,saved_prefill)):
            problem("GAP_UNDECLARED_PAYLOAD", "Gap arrays require an explicit recorded operation")
        return {"active":False,"issues":issues,"masks":prefill or {},"measurements":{}}
    if completion is None:completion = declared
    if not isinstance(completion,dict) or completion != declared:
        problem("GAP_METADATA_BINDING", "Gap provenance argument must equal metadata.gap_completion")
        completion = completion if isinstance(completion,dict) else {}
    if (completion.get("schema") != "eafd.nearest_valid_surface_completion.v3"
            or completion.get("coordinate_frame") != "pre_fill_output_pixel_centers"
            or completion.get("method") != "nearest_local_quilt_exact_copy"
            or completion.get("tie_policy") != "nearest_EDT_distance_then_candidate_squared_distance_y_x_stable_MSE_and_SciPy_graph_cut"
            or not isinstance(completion.get("scipy_version"),str) or not completion["scipy_version"]):
        problem("GAP_POLICY", "Nearest gap copying requires the explicit coordinate frame, exact method, tie rule, and backend version")
    policy = metadata.get("gap_completion_policy",{})
    if (not isinstance(policy,dict) or policy.get("required") is not True
            or policy.get("method") != completion.get("method")
            or policy.get("source_policy") != "immutable_pre_fill_valid_output_pixels"
            or policy.get("label_policy") != "same_source_index_CFGD_copy"
            or policy.get("patch_policy") != completion.get("patch_policy")):
        problem("GAP_SELECTED_POLICY", "Gap operation must match the selected immutable-source RGB+CFGD policy")
    empty_result = {"active":True,"issues":issues,"masks":{},"measurements":{}}
    if (not isinstance(valid,np.ndarray) or valid.dtype != bool or valid.shape != (SIZE,SIZE)
            or not valid.any() or np.any(valid & ~_expected_circle())):
        problem("GAP_VALID_MASK", "Pre-fill validity must be a nonempty Boolean2048 mask inside the exact circle")
        return empty_result
    target = _expected_circle() & ~valid
    targets = np.flatnonzero(target)
    if (not isinstance(sources,np.ndarray) or sources.dtype != np.int32 or sources.ndim != 1
            or len(sources) != len(targets) or np.any(sources<0) or np.any(sources>=SIZE*SIZE)
            or not valid.ravel()[sources].all()):
        problem("GAP_SOURCE_MAP", "Gap source coordinates must be int32[N] from immutable valid pixels in target row-major order")
        return empty_result
    patch_issues, selected_distances = _gap_patch_replay(valid,_expected_circle(),completion,sources)
    issues.extend(patch_issues)
    if not isinstance(prefill,Mapping) or set(prefill)!=set(FACTORS):
        problem("GAP_PREFILL_MASK_KEYS", "All four pre-fill masks are required")
        return empty_result
    expected = {}; before_counts={}; after_counts={}; copied_counts={}; hashes={}
    for f in FACTORS:
        mask = prefill[f]
        if not isinstance(mask,np.ndarray) or mask.dtype != bool or mask.shape != valid.shape:
            problem("GAP_PREFILL_MASK_FORMAT", "Pre-fill labels must be Boolean2048 masks: "+f);continue
        if np.any(mask & ~valid):problem("GAP_LABEL_OUTSIDE_VALID", "Pre-fill factor pixels must belong to real valid surface: "+f)
        if saved_prefill is not None and (not isinstance(saved_prefill,Mapping) or f not in saved_prefill
                or not isinstance(saved_prefill[f],np.ndarray) or saved_prefill[f].dtype != bool
                or not np.array_equal(saved_prefill[f],mask)):
            problem("GAP_PREFILL_SOURCE_UNION", "Saved pre-fill labels differ from preserved source support: "+f)
        result=mask.copy();result.ravel()[targets]=mask.ravel()[sources];expected[f]=result
        if final_masks is not None and (f not in final_masks or not np.array_equal(final_masks[f],result)):
            problem("GAP_FACTOR_COPY", "Final labels must copy the same source's full four-factor vector, including zero: "+f)
        before_counts[f]=int(mask.sum());after_counts[f]=int(result.sum());copied_counts[f]=int(mask.ravel()[sources].sum())
        hashes[f]=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
    if saved_prefill is not None and (not isinstance(saved_prefill,Mapping) or set(saved_prefill)!=set(FACTORS)):
        problem("GAP_SAVED_PREFILL_KEYS", "Saved pre-fill masks must contain exactly C/F/G/D")
    rgb_ok=isinstance(image,np.ndarray) and image.dtype==np.uint8 and image.shape==(SIZE,SIZE,3)
    if not rgb_ok:problem("GAP_RGB_REQUIRED", "Saved RGB output is required for exact nearest-copy verification")
    else:
        if not np.array_equal(image.reshape(-1,3)[targets],image.reshape(-1,3)[sources]):
            problem("GAP_RGB_COPY", "Gap RGB differs from its recorded immutable valid source")
        if completion.get("pre_fill_valid_RGB_sha256")!=hashlib.sha256(image[valid].tobytes()).hexdigest():
            problem("GAP_VALID_RGB_CHANGED", "Pixels outside the gap differ from the recorded pre-fill valid RGB")
    if completion.get("pre_fill_masks_sha256")!=hashes:
        problem("GAP_PREFILL_MASK_HASH", "Recorded pre-fill label hashes differ from actual source-derived masks")
    if (completion.get("pre_fill_valid_sha256")!=hashlib.sha256(valid.astype(np.uint8).tobytes()).hexdigest()
            or completion.get("source_flat_indices_sha256")!=hashlib.sha256(sources.astype("<i4",copy=False).tobytes()).hexdigest()):
        problem("GAP_ARRAY_HASH", "Gap validity or source-coordinate hash differs from actual payload")
    true_flags=("RGB_and_all_factor_labels_share_source_index","source_is_immutable_pre_fill_valid",
        "original_valid_RGB_and_masks_preserved","outside_ROI_unchanged","new_membership_uses_source_labels_including_zero")
    if (any(completion.get(k) is not True for k in true_flags)
            or completion.get("recursive_copy_performed") is not False
            or completion.get("random_source_selection") is not False
            or completion.get("target_order")!="row_major_flatnonzero_ROI_and_not_pre_fill_valid"
            or completion.get("source_index_dtype")!="int32" or completion.get("shape_hw")!=[SIZE,SIZE]):
        problem("GAP_COPY_CONTRACT", "Gap copy contract must preserve immutable pixels and identical RGB/label sources")
    actual={"roi_pixels":int(_expected_circle().sum()),"pre_fill_valid_pixels":int(valid.sum()),
        "target_pixels":len(targets),"filled_pixels":len(targets),"source_unique_pixels":len(np.unique(sources)),
        "factor_pixels_before":before_counts,"factor_pixels_after":after_counts,"copied_factor_pixels":copied_counts,
        "max_distance_pixels":float(selected_distances.max()) if len(targets) else 0.,
        "mean_distance_pixels":float(selected_distances.mean()) if len(targets) else 0.}
    for k,value in actual.items():
        claim=completion.get(k)
        if not _structured_evidence_matches(claim,value):problem("GAP_MEASUREMENT", "Gap measurement differs from actual pixels: "+k)
    return {"active":True,"issues":issues,"masks":expected,"measurements":actual,"completion":completion}


def _partial_surface_replay(native_roi, native_masks, transform):
    """Reproduce mask-only partial normalization from original ROI geometry."""
    from PIL import Image
    if not isinstance(native_roi,np.ndarray) or native_roi.dtype != bool or native_roi.ndim != 2 or not native_roi.any():
        raise ValueError("Verified original nonempty ROI required for partial surface replay")
    if not isinstance(transform,dict) or transform.get("schema")!="eafd.partial_surface_preparation.v1":
        raise ValueError("Nearest completion requires explicit partial surface normalization")
    y,x=np.nonzero(native_roi);x0,y0,x1,y1=int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)
    cx,cy=(x0+x1-1)/2.,(y0+y1-1)/2.
    radial=float(np.hypot(np.abs(x-cx)+.5,np.abs(y-cy)+.5).max());scale=(SIZE/2.-3.)/radial
    side=SIZE/scale;left,top=cx+.5-side/2.,cy+.5-side/2.;right,bottom=left+side,top+side
    h,w=native_roi.shape
    pl,pt=max(0,int(math.ceil(-left))+4),max(0,int(math.ceil(-top))+4)
    pr,pb=max(0,int(math.ceil(right-w))+4),max(0,int(math.ceil(bottom-h))+4)
    box=(left+pl,top+pt,right+pl,bottom+pt)
    angle=transform.get("angle_degrees_counterclockwise")
    if not _finite_number(angle) or not 0<=angle<360:raise ValueError("Invalid partial-surface rotation")
    a=math.radians(angle);linear=scale*np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
    forward=np.eye(3);forward[:2,:2]=linear;forward[:2,2]=[1023.5,1023.5]-linear@np.array([cx,cy])
    for key,value in {"native_shape_hw":[h,w],"output_shape_hw":[SIZE,SIZE],"native_ROI_bbox_xyxy":[x0,y0,x1,y1],
            "native_bbox_center_xy":[cx,cy],"scale":scale,"forward_affine_pixel_centers":forward.tolist(),
            "inverse_affine_pixel_centers":np.linalg.inv(forward).tolist(),"resize_box_padded_xyxy":list(box),
            "padding_tblr":[pt,pb,pl,pr]}.items():
        if not _structured_evidence_matches(transform.get(key),value):raise ValueError("Partial surface transform differs from original ROI: "+key)
    def render(mask):
        if not isinstance(mask,np.ndarray) or mask.dtype!=bool or mask.shape!=native_roi.shape or np.any(mask&~native_roi):
            raise ValueError("Source surface masks must be Boolean and inside native ROI")
        padded=np.pad(mask.astype(np.uint8)*255,((pt,pb),(pl,pr)))
        image=Image.fromarray(padded).resize((SIZE,SIZE),Image.Resampling.NEAREST,box=box)
        if angle:image=image.rotate(angle,resample=Image.Resampling.NEAREST,expand=False)
        output=np.asarray(image)>0
        if np.any(output&~_expected_circle()):raise ValueError("Partial surface source support would clip outside circle")
        return output
    return render(native_roi),{f:render(v) for f,v in native_masks.items()}


def _context_view_raster(native_context, record):
    """Replay source context crop; unlike core support, context may clip at canvas."""
    t=record["placement"]["transform"];x0,y0,x1,y1=t["original_bbox_xyxy"]
    crop=native_context[y0:y1,x0:x1]
    if list(crop.shape)!=t["source_crop_shape_hw"]:raise ValueError("Context crop shape mismatch")
    if _fine_D_rasterization(record) is not None:return _fine_D_render_crop(crop,record)>0
    scale=record["scale"];nh,nw=max(1,round(crop.shape[0]*scale)),max(1,round(crop.shape[1]*scale))
    raster=crop[_nearest_axis_indices(crop.shape[0],nh)[:,None],_nearest_axis_indices(crop.shape[1],nw)[None,:]]
    raster=np.rot90(raster,int(t["rotation_degrees_ccw"]//90))
    if t["flip_lr"]:raster=np.fliplr(raster)
    if list(raster.shape)!=t["transformed_crop_shape_hw"]:raise ValueError("Context transformed shape mismatch")
    return raster


def _gap_source_surface_checks(metadata,source_rows,source_masks,source_rois,valid,prefill):
    issues=[]
    try:
        positive=metadata["image_class"]==1
        role="background" if positive else "negative";summary=metadata["source"][role];key=summary["key"]
        if not isinstance(source_rois,Mapping) or key not in source_rois:raise ValueError("Verified source ROI required for gap validity authority: "+key)
        native={}
        if not positive:
            if not isinstance(source_masks,Mapping):raise ValueError("Negative gap proof needs verified native factor masks")
            native={f:source_masks[(key,f)] for f in FACTORS}
        initial,initial_masks=_partial_surface_replay(source_rois[key],native,metadata["background_transform" if positive else "surface_transform"])
        if positive:
            expected=initial.copy();occupied=np.zeros_like(initial)
            records=metadata["contributions"];groups={}
            for r in records:groups.setdefault(r["patch_id"],[]).append(r)
            placements=metadata.get("placement",{}).get("placements")
            if not isinstance(placements,list) or [p.get("factor") for p in placements]!=list(groups):raise ValueError("Actual factor-paste order must match recorded patch contributions")
            for p in placements:
                patch=p["factor"];group=groups[patch];record=group[0];donor=record["donor_key"]
                roi_native=source_rois[donor];full={f:source_masks[(donor,f)] for f in FACTORS}
                selected,_=_source_component_closure(full,patch);native_core=np.logical_or.reduce(list(selected.values()))
                native_context=(roi_native&~np.logical_or.reduce(list(full.values())))|native_core
                context=_context_view_raster(native_context,record)
                core=np.zeros_like(initial)
                for r in group:core|=_reconstruct_selected_factor(selected[r["factor"]],r)
                ox,oy=record["placement"]["transform"]["origin_xy"];height,width=context.shape
                x0,y0,x1,y1=max(0,ox),max(0,oy),min(SIZE,ox+width),min(SIZE,oy+height)
                if not x0<x1 or not y0<y1:raise ValueError("Pasted context does not intersect output")
                local_core=core[y0:y1,x0:x1];local_context=context[y0-oy:y1-oy,x0-ox:x1-ox]
                feather=p.get("context_feather_pixels")
                if not _finite_number(feather):raise ValueError("Explicit finite context feather required")
                support=local_core.copy()
                if feather>0:
                    alpha=np.maximum(0.,1.-ndimage.distance_transform_edt(~local_core)/feather).astype(np.float32)
                    alpha[~local_context|~_expected_circle()[y0:y1,x0:x1]|occupied[y0:y1,x0:x1]]=0
                    alpha[local_core]=1;support=alpha>0
                expected[y0:y1,x0:x1]|=support;occupied|=core
            expected|=prefill["D"]
        else:
            expected=initial
            for f in FACTORS:
                if not np.array_equal(prefill[f],initial_masks[f]):raise ValueError("Negative pre-fill labels differ from original shared surface transform: "+f)
        if not np.array_equal(expected,valid):raise ValueError("Pre-fill valid mask differs from original ROI plus actual source-context/core composition")
    except (KeyError,ValueError,TypeError,IndexError,OverflowError) as error:
        issues.append({"code":"GAP_SOURCE_SURFACE_REPLAY","message":str(error)})
    return issues


def _D_radial_gap_mask(mask, owner_map=None):
    """Independent B4-endpoint ray replay in canonical output coordinates."""
    circle = _expected_circle()
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    boundary = circle & ~ndimage.binary_erosion(circle, structure=cross, border_value=0)
    ey, ex = np.nonzero(boundary)
    t = np.linspace(0., 1., SIZE // 2 + 1)
    center = (SIZE - 1) / 2
    gap = np.zeros_like(circle)
    assigned = np.full(mask.shape, -1, np.int32) if owner_map is not None else None
    conflict = False
    supported = 0
    max_gap = 0.
    steps = np.arange(t.size)
    for start in range(0, len(ex), 128):
        qx, qy = ex[start:start+128], ey[start:start+128]
        x = np.floor(center + (qx[:, None]-center)*t[None, :] + .5).astype(np.int32)
        y = np.floor(center + (qy[:, None]-center)*t[None, :] + .5).astype(np.int32)
        hit = mask[y, x]
        last = np.where(hit, steps[None, :], -1).max(axis=1)
        has = last >= 0
        supported += int(has.sum())
        for i in np.flatnonzero(has):
            j = last[i]
            max_gap = max(max_gap, float(np.hypot(qx[i]-center, qy[i]-center)
                                       - np.hypot(x[i, j]-center, y[i, j]-center)))
            gap[y[i, j+1:], x[i, j+1:]] = True
            if assigned is not None:
                target_y,target_x=y[i,j+1:],x[i,j+1:]
                owner=int(owner_map[y[i,j],x[i,j]])
                existing=assigned[target_y,target_x]
                conflict |= bool(owner < 0 or np.any((existing>=0)&(existing!=owner)))
                assigned[target_y,target_x]=owner
    gap &= circle & ~mask
    stats={"supported_rays": supported, "gap_pixels": int(gap.sum()),"maximum_radial_gap_px": max_gap}
    if assigned is not None:
        stats.update(_proposed_owners=assigned,owner_conflict=conflict)
    return gap, stats


@lru_cache(maxsize=1)
def _D_dense_angle_field():
    """Map every output pixel to its nearest circular B4 endpoint angle."""
    circle = _expected_circle()
    cross = np.array([[0,1,0],[1,1,1],[0,1,0]], bool)
    boundary = circle & ~ndimage.binary_erosion(circle, structure=cross, border_value=0)
    ey, ex = np.nonzero(boundary)
    center = (SIZE-1)/2
    tau = 2*math.pi
    angles = np.mod(np.arctan2(ey-center, ex-center), tau)
    order = np.argsort(angles, kind="stable")
    angles, ex, ey = angles[order], ex[order], ey[order]
    coordinates = np.arange(SIZE, dtype=np.float64)-center
    query = np.mod(np.arctan2(coordinates[:,None], coordinates[None,:]), tau)
    right = np.searchsorted(angles, query, side="right") % len(angles)
    left = (right-1) % len(angles)
    left_distance = np.mod(query-angles[left], tau)
    right_distance = np.mod(angles[right]-query, tau)
    nearest = np.where(left_distance <= right_distance, left, right).astype(np.int32)
    radius = np.hypot(coordinates[:,None], coordinates[None,:])
    for array in (ex, ey, nearest, radius):
        array.flags.writeable = False
    return ex, ey, nearest, radius


def _D_dense_radial_gap_mask(mask, owner_map=None, *, reference_mask, reference_owner_map=None):
    """Independent dense pixel-center coverage plus legacy digital tail union.

    Radial thresholds and owners are fixed from original base D before any
    extension. Using current D here would hide holes once ray endpoints fill.
    This does not fill arbitrary holes inside the original D.
    """
    if not isinstance(reference_mask,np.ndarray) or reference_mask.dtype != bool or reference_mask.shape != mask.shape:
        raise ValueError("Dense outer-rim verification needs the original Boolean base D")
    if owner_map is not None and (not isinstance(reference_owner_map,np.ndarray) or reference_owner_map.shape != mask.shape):
        raise ValueError("Dense outer-rim verification needs original D owner assignments")
    digital, stats = _D_radial_gap_mask(mask, owner_map)
    ex, ey, nearest, radius = _D_dense_angle_field()
    center = (SIZE-1)/2
    t = np.linspace(0., 1., SIZE//2+1)
    steps = np.arange(t.size)
    last_radius = np.full(len(ex), np.inf, np.float64)
    last_owner = np.full(len(ex), -1, np.int32) if owner_map is not None else None
    for start in range(0, len(ex), 128):
        qx, qy = ex[start:start+128], ey[start:start+128]
        x = np.floor(center+(qx[:,None]-center)*t[None,:]+.5).astype(np.int32)
        y = np.floor(center+(qy[:,None]-center)*t[None,:]+.5).astype(np.int32)
        last = np.where(reference_mask[y,x], steps[None,:], -1).max(axis=1)
        present = np.flatnonzero(last >= 0)
        if len(present):
            px, py = x[present,last[present]], y[present,last[present]]
            last_radius[start+present] = np.hypot(px-center,py-center)
            if last_owner is not None:
                last_owner[start+present] = reference_owner_map[py,px]
    eligible = _expected_circle() & (radius > last_radius[nearest]+1e-9)
    dense = eligible & ~mask
    union = digital | dense
    if owner_map is not None:
        proposed = stats["_proposed_owners"]
        dense_owners = last_owner[nearest]
        conflict = bool(np.any(dense & (dense_owners < 0))
            or np.any(dense & digital & (proposed != dense_owners)))
        proposed[dense] = dense_owners[dense]
        stats["owner_conflict"] |= conflict
    stats.update(gap_pixels=int(union.sum()), dense_gap_pixels=int(dense.sum()),
        digital_gap_pixels=int(digital.sum()),
        dense_eligible_outer_field_pixels=int(eligible.sum()),
        dense_supported_boundary_rays=int(np.isfinite(last_radius).sum()),
        ROI_pixel_centers_checked=int(_expected_circle().sum()),
        geometry_policy="nearest_B4_angle_radial_lastD_v1")
    return union, stats


def _D_extension_checks(metadata, by_id, contribution_masks, image, records, masks, source_indices):
    """Validate new synthetic membership separately from original D replay."""
    issues, measurements = [], {}
    empty = np.zeros((SIZE, SIZE), dtype=bool)

    def problem(code, message, eid=None):
        item = {"code": code, "message": message, "factor": "D"}
        if eid is not None:
            item["extension_id"] = eid
        issues.append(item)

    declared = metadata.get("synthetic_extensions", [])
    if records is None:
        records = declared
    elif records != declared:
        problem("D_EXTENSION_METADATA_MISMATCH", "Passed extension records must exactly match metadata.synthetic_extensions.")
    masks = {} if masks is None else masks
    source_indices = {} if source_indices is None else source_indices
    if not isinstance(records, list) or not isinstance(masks, Mapping) or not isinstance(source_indices, Mapping):
        problem("D_EXTENSION_INPUTS", "Synthetic extensions require a list, Boolean mask mapping and int32 copy-coordinate mapping.")
        return {"issues": issues, "union": empty, "records": [], "measurements": measurements}
    ids = [r.get("extension_id") for r in records if isinstance(r, dict)]
    if (len(ids) != len(records) or any(not isinstance(v, str) or not v for v in ids)
            or len(set(ids)) != len(ids) or set(ids) != set(masks) or set(ids) != set(source_indices)):
        problem("D_EXTENSION_KEYS", "Extension ids and both saved array mappings must match exactly without duplicates.")
        return {"issues": issues, "union": empty, "records": [], "measurements": measurements}
    completion = metadata.get("D_boundary_completion_policy", {})
    required = isinstance(completion, dict) and completion.get("required") is True
    if not records and not required:
        return {"issues": issues, "union": empty, "records": records, "measurements": measurements}
    gap_limit = completion.get("max_radial_gap_px") if isinstance(completion, dict) else None
    area_limit = completion.get("max_extension_fraction") if isinstance(completion, dict) else None
    iteration_limit = completion.get("max_iterations") if isinstance(completion, dict) else None
    if (not required or not _finite_number(gap_limit) or gap_limit <= 0
            or not _finite_number(area_limit) or area_limit <= 0
            or not _integer(iteration_limit) or not 1 <= iteration_limit <= 64):
        problem("D_COMPLETION_LIMITS", "Boundary completion requires explicit finite positive gap/area limits and an integer iteration bound1..64, bound to the selected run configuration.")
        gap_limit, area_limit, iteration_limit = 32., .25, 16
    rgb_ok = isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.shape == (SIZE, SIZE, 3)
    if records and not rgb_ok:
        problem("D_EXTENSION_RGB_REQUIRED", "Exact texture-copy verification requires the saved uint8 RGB output.")
    base = {f: np.zeros_like(empty) for f in FACTORS}
    valid_parts = {}
    for cid, cp in by_id.items():
        part = contribution_masks.get(cid)
        if isinstance(part, np.ndarray) and part.dtype == np.bool_ and part.shape == empty.shape:
            valid_parts[cid] = part
            base[cp["factor"]] |= part
    cfg = base["C"] | base["F"] | base["G"]
    base_union = cfg | base["D"]
    union = empty.copy()
    owner_counts = {}
    for record in records:
        eid = record["extension_id"]
        parent = by_id.get(record.get("parent_contribution_id"))
        if not isinstance(parent, dict) or parent.get("factor") != "D" or parent["contribution_id"] not in valid_parts:
            problem("D_EXTENSION_PARENT", "Extension requires one real, preserved original D contribution as its parent.", eid)
            continue
        parent_mask = valid_parts[parent["contribution_id"]]
        if (record.get("factor") != "D" or record.get("role") != "synthetic_D_boundary_extension"
                or record.get("coordinate_frame") != "pre_extension_output_pixels"
                or record.get("donor_key") != parent.get("donor_key") or record.get("donor_id") != parent.get("donor_id")
                or record.get("creates_new_synthetic_membership") is not True or record.get("original_D_preserved") is not True):
            problem("D_EXTENSION_IDENTITY", "Synthetic D membership must explicitly identify its unchanged parent, source donor and pre-extension output coordinate frame.", eid)
        extension = masks[eid]
        if not isinstance(extension, np.ndarray) or extension.dtype != np.bool_ or extension.shape != empty.shape:
            problem("D_EXTENSION_MASK_FORMAT", "Extension mask must be Boolean2048x2048.", eid)
            continue
        count = int(extension.sum())
        if not count or not _integer(record.get("visible_pixels")) or record["visible_pixels"] != count:
            problem("D_EXTENSION_COUNT", "Extension must be nonempty and record its exact new pixel count.", eid)
        if np.any(extension & (~_expected_circle() | base_union | union)):
            problem("D_EXTENSION_OVERLAP", "Extension must be inside the ROI and cannot overwrite any base factor or another extension.", eid)
        copy_map = source_indices[eid]
        valid_map = (isinstance(copy_map, np.ndarray) and copy_map.dtype == np.int32 and copy_map.ndim == 1
                     and len(copy_map) == count and np.all(copy_map >= 0) and np.all(copy_map < SIZE*SIZE))
        if not valid_map:
            problem("D_EXTENSION_COPY_MAP", "Source coordinates must be int32[N] aligned with row-major true extension pixels.", eid)
        else:
            pure = parent_mask & ~cfg
            if not pure.ravel()[copy_map].all():
                problem("D_EXTENSION_IMPURE_SOURCE", "Every texture source pixel must lie in the same parent's base D and outside all C/F/G support.", eid)
            if rgb_ok and not np.array_equal(image.reshape(-1, 3)[np.flatnonzero(extension)], image.reshape(-1, 3)[copy_map]):
                problem("D_EXTENSION_RGB_COPY", "Saved extension RGB differs from its exact, unchanged pure-D source pixels.", eid)
        distance = ndimage.distance_transform_edt(~parent_mask)
        maximum_distance = float(distance[extension].max()) if count else 0.
        if maximum_distance > gap_limit + 1e-6:
            problem("D_EXTENSION_DISTANCE_CAP", "Synthetic D rim completion exceeds the selected distance cap from its own original D parent.", eid)
        labels, n = ndimage.label(extension, np.ones((3, 3), np.uint8))
        touching = ndimage.binary_dilation(parent_mask, structure=np.ones((3, 3), bool))
        ids_touching = set(int(v) for v in np.unique(labels[touching]) if v)
        if ids_touching != set(range(1, n+1)):
            problem("D_EXTENSION_DISCONNECTED", "Every synthetic extension component must directly connect to the preserved original D parent.", eid)
        owner = parent["contribution_id"]
        owner_counts[owner] = owner_counts.get(owner, 0) + count
        provenance = record.get("boundary_fill_provenance", {})
        limits = provenance.get("limits", {}) if isinstance(provenance, dict) else {}
        if (not isinstance(provenance, dict) or provenance.get("schema") != "eafd.D_boundary_fill.v1"
                or provenance.get("copy_coordinate_frame") != "pre_extension_output_pixels"
                or limits.get("max_radial_gap_px") != gap_limit or limits.get("max_extension_fraction") != area_limit
                or limits.get("max_iterations") != iteration_limit or provenance.get("original_D_preserved") is not True
                or provenance.get("CFG_unchanged") is not True or provenance.get("exact_source_RGB_copy") is not True):
            problem("D_EXTENSION_GAP_POLICY", "Extension provenance must match the explicitly selected boundary-gap, area and iteration limits.", eid)
        if valid_map:
            try:
                _D_texture_patch_map_check(record,extension,copy_map,parent_mask & ~cfg)
            except (ValueError,TypeError,KeyError,IndexError) as error:
                problem("D_EXTENSION_TEXTURE_PATCH",str(error),eid)
        measurements[eid] = {"new_synthetic_D_pixels": count, "parent_contribution_id": owner,
            "maximum_distance_to_parent_D_px": maximum_distance, "connected_extension_regions": int(n),
            "source_native_pixels_added": 0}
        union |= extension
    if required:
        provenance = metadata.get("D_boundary_fill_provenance", {})
        limits = provenance.get("limits", {}) if isinstance(provenance, dict) else {}
        if (not isinstance(provenance, dict) or provenance.get("schema") != "eafd.D_boundary_fill.v1"
                or limits.get("max_radial_gap_px") != gap_limit or limits.get("max_extension_fraction") != area_limit
                or limits.get("max_iterations") != iteration_limit or provenance.get("original_D_preserved") is not True
                or provenance.get("CFG_unchanged") is not True or provenance.get("exact_source_RGB_copy") is not True):
            problem("D_COMPLETION_PROVENANCE", "Required boundary completion needs the explicit bounded operation provenance, including zero-extension cases.")
        if not base["D"].any():
            problem("D_COMPLETION_BASE_REQUIRED", "Required D completion must retain a nonempty original D base.")
    if base["D"].any():
        operation = metadata.get("D_boundary_fill_provenance")
        if not isinstance(operation,dict) and records:
            operation=records[0].get("boundary_fill_provenance")
        if isinstance(operation,dict):
            if (operation.get("base_D_pixels")!=int(base["D"].sum())
                    or operation.get("extension_pixels")!=int(union.sum())
                    or not _finite_number(operation.get("extension_fraction_of_base_D"))
                    or not _close(operation["extension_fraction_of_base_D"],int(union.sum())/int(base["D"].sum()))):
                problem("D_EXTENSION_OPERATION_COUNTS","Boundary operation counts must equal preserved base support and genuinely new synthetic pixels.")
            if any(record.get("boundary_fill_provenance") != operation for record in records):
                problem("D_EXTENSION_OPERATION_BINDING","All extension records must retain the same complete boundary-operation provenance.")
        if int(union.sum()) > area_limit * int(base["D"].sum()) + 1e-9:
            problem("D_EXTENSION_AREA_CAP", "Total synthetic D completion exceeds the selected fraction of original transformed D support.")
        for owner, pixels in owner_counts.items():
            if pixels > area_limit * int(valid_parts[owner].sum()) + 1e-9:
                problem("D_EXTENSION_OWNER_AREA_CAP", "One source D owner's synthetic completion exceeds the selected fraction of its original support.")
        # Dense-v1 prevents raster holes between sampled digital rays. Legacy
        # artifacts remain replayable but do not receive a dense-coverage claim.
        dense_definition = operation.get("dense_outer_rim_definition") if isinstance(operation,dict) else None
        dense_required = dense_definition is not None
        dense_contract = {"version":"nearest_B4_angle_radial_lastD_v1",
            "initialization":"legacy_digital_closure_then_dense_completion",
            "tie_break":"circular_left_when_equal", "radial_tolerance_px":1e-9,
            "owner_policy":"last_D_on_assigned_B4_ray", "coverage":"all_ROI_pixel_centers",
            "depth_reference":"original_base_D_before_any_extension"}
        if dense_required and (not isinstance(dense_definition,dict)
                or any(dense_definition.get(k) != v for k,v in dense_contract.items())):
            problem("D_EXTENSION_DENSE_POLICY", "Unknown or malformed dense outer-rim definition.")
        measurements["outer_rim_geometry_policy"] = "nearest_B4_angle_radial_lastD_v1" if dense_required else "legacy_sampled_B4_rays_only"
        # Reconstruct the new pixels independently of generator and reported masks.
        radial = base["D"].copy()
        parent_number={cid:i for i,cid in enumerate(sorted(cid for cid,cp in by_id.items() if cp["factor"]=="D" and cid in valid_parts))}
        radial_owners=np.full(radial.shape,-1,np.int32)
        for cid,number in parent_number.items():radial_owners[valid_parts[cid]]=number
        original_owners = radial_owners.copy()
        def dense_scanner(current, owners=None):
            return _D_dense_radial_gap_mask(current,owners,reference_mask=base["D"],reference_owner_map=original_owners)
        gap_function = dense_scanner if dense_required else _D_radial_gap_mask
        before = None
        added_steps = 0
        legacy_pixels = 0
        dense_before_stats = dense_scanner(base["D"])[1] if dense_required else None
        dense_after_legacy_stats = None
        phase_iterations = {}
        phases = [("legacy_digital", _D_radial_gap_mask)]
        if dense_required:
            phases.append(("dense", dense_scanner))
        for phase, scanner in phases:
            if phase == "dense":
                legacy_pixels = int((radial & ~base["D"]).sum())
                dense_after_legacy_stats = dense_scanner(radial)[1]
            phase_iterations[phase] = 0
            while added_steps < iteration_limit:
                missing, current = scanner(radial,radial_owners)
                proposed = current.pop("_proposed_owners")
                if current["owner_conflict"]:
                    problem("D_EXTENSION_RADIAL_OWNER_CONFLICT", "Different original D owners claim the same outward rim pixel.")
                    break
                if before is None:
                    before = current
                if not missing.any():
                    break
                if np.any(missing & cfg):
                    problem("D_EXTENSION_RADIAL_CFG_COLLISION", "Closing an outward D gap would overwrite original C/F/G support.")
                    break
                radial |= missing
                radial_owners[missing] = proposed[missing]
                added_steps += 1
                phase_iterations[phase] += 1
        measurements["geometry_closure_iterations"] = phase_iterations
        expected = radial & ~base["D"]
        remaining, after = gap_function(base["D"] | union)
        if not np.array_equal(expected, union):
            problem("D_EXTENSION_NOT_RADIAL_GAP", "Added D must exactly equal the declared iterated outer-rim geometry, not arbitrary nearby pixels.")
        for record in records:
            eid=record["extension_id"];parent=record.get("parent_contribution_id")
            extension=masks.get(eid)
            if parent in parent_number and isinstance(extension,np.ndarray) and extension.shape==radial.shape and extension.dtype==bool:
                if np.any(radial_owners[extension]!=parent_number[parent]):
                    problem("D_EXTENSION_WRONG_RADIAL_OWNER","New D pixels must inherit the original D owner assigned by their declared outward-rim geometry.",eid)
        if remaining.any():
            problem("D_EXTENSION_RESIDUAL_GAP", "Final D still leaves pixels uncovered in its declared supported outer-rim geometry.")
        if before and before["maximum_radial_gap_px"] > gap_limit + 1e-6:
            problem("D_EXTENSION_RADIAL_GAP_CAP", "Pre-extension radial gap exceeds the explicitly selected bounded fallback.")
        if dense_required:
            def public_dense(stats):
                return {"ROI_pixel_centers_checked":stats["ROI_pixel_centers_checked"],
                    "D_supported_boundary_rays":stats["dense_supported_boundary_rays"],
                    "eligible_outer_field_pixels":stats["dense_eligible_outer_field_pixels"],
                    "unfilled_outer_field_pixels":stats["dense_gap_pixels"],
                    "dense_zero_gap":stats["dense_gap_pixels"] == 0}
            actual_dense = {"before_dense_outer_rim_metrics":public_dense(dense_before_stats),
                "after_legacy_dense_outer_rim_metrics":public_dense(dense_after_legacy_stats),
                "after_dense_outer_rim_metrics":public_dense(after),
                "legacy_extension_pixels":legacy_pixels,
                "legacy_closure_iterations":phase_iterations["legacy_digital"],
                "dense_closure_iterations":phase_iterations.get("dense",0),
                "closure_iterations":added_steps}
            if any(operation.get(k) != v for k,v in actual_dense.items()):
                problem("D_EXTENSION_DENSE_MEASUREMENTS", "Dense pixel counts and phase iteration claims differ from independent original-base reconstruction.")
            measurements["dense_outer_rim"] = actual_dense
        measurements["radial_before"] = before
        measurements["radial_after"] = after
    return {"issues": issues, "union": union, "records": records, "measurements": measurements}


def _D_texture_patch_map_check(record, extension, source_indices, pure_parent):
    """Replay exact 2-D copies and a disjoint partition of written pixels.

    Coherent-v2 windows may overlap; their canonical target runs identify only
    pixels first written by that patch. Historical grid copies retain their
    original extension-intersection interpretation.
    """
    provenance = record.get("boundary_fill_provenance", {})
    patches = provenance.get("texture_patches")
    owner = record.get("owner_id")
    policy = provenance.get("texture_copy_policy", {})
    if not isinstance(policy, dict):
        raise ValueError("Texture copy policy must be a record")
    version = policy.get("version")
    coherent = version == "outward_front_exact_RGB_coherent_patches_v2"
    if version is not None and not coherent:
        raise ValueError("Unknown texture copy policy version")
    edges = (33, 17, 9, 7, 5, 3) if coherent else (9, 7, 5, 3)
    if provenance.get("limits", {}).get("texture_patch_edges") != list(edges):
        raise ValueError("Declared texture-patch edges disagree with the copy policy")
    if not _integer(owner) or not isinstance(patches, list):
        raise ValueError("Texture completion requires an explicit owner and 2-D texture-patch records")
    lookup = np.full(extension.shape, -1, np.int32)
    lookup.ravel()[np.flatnonzero(extension)] = source_indices
    covered = np.zeros_like(extension)
    for patch_index, patch in enumerate(patches):
        if not isinstance(patch, dict) or not _integer(patch.get("owner_id")):
            raise ValueError("Texture patch must name an integer owner")
        if coherent and (not _integer(patch.get("patch_id")) or patch["patch_id"] != patch_index):
            raise ValueError("Coherent texture patch IDs must follow the global copy order")
        if not coherent and "target_runs_y_x0_x1" in patch:
            raise ValueError("Target runs require the explicit coherent-v2 copy policy")
        if patch.get("owner_id") != owner:
            continue
        edge = patch.get("edge")
        target = patch.get("target_tile_bbox_xyxy")
        source = patch.get("source_patch_bbox_xyxy")
        if not _integer(edge) or edge not in edges or any(not isinstance(b, list) or len(b) != 4 or not all(_integer(v) for v in b) for b in (target, source)):
            raise ValueError("Texture patches require supported square source windows and integer boxes")
        x0, y0, x1, y1 = target
        sx, sy, sx1, sy1 = source
        if not (0 <= x0 < x1 <= SIZE and 0 <= y0 < y1 <= SIZE and x1-x0 <= edge and y1-y0 <= edge
                and 0 <= sx < sx1 <= SIZE and 0 <= sy < sy1 <= SIZE and sx1-sx == edge and sy1-sy == edge):
            raise ValueError("Texture patch box escapes the frame or changes square geometry")
        if not pure_parent[sy:sy1, sx:sx1].all():
            raise ValueError("The complete 2-D source texture patch must be pure D from this same parent")
        if coherent:
            runs = patch.get("target_runs_y_x0_x1")
            if not isinstance(runs, list) or not runs:
                raise ValueError("Coherent texture copies require nonempty actual target runs")
            local = np.zeros((y1-y0, x1-x0), bool)
            previous = None
            for run in runs:
                if not isinstance(run, list) or len(run) != 3 or not all(_integer(v) for v in run):
                    raise ValueError("Target runs require integer [y, x0, x1) coordinates")
                ry, rx0, rx1 = run
                if not (y0 <= ry < y1 and x0 <= rx0 < rx1 <= x1):
                    raise ValueError("Actual target run escapes its translated texture window")
                if previous is not None and (ry < previous[0] or (ry == previous[0] and rx0 <= previous[2])):
                    raise ValueError("Target runs must be sorted, disjoint, and maximally merged on each row")
                local[ry-y0, rx0-x0:rx1-x0] = True
                previous = run
            if np.any(local & ~extension[y0:y1, x0:x1]):
                raise ValueError("Actual target runs include pixels outside this owner's extension")
        else:
            local = extension[y0:y1, x0:x1]
        yy, xx = np.nonzero(local)
        if not len(xx) or not _integer(patch.get("copied_pixels")) or patch["copied_pixels"] != len(xx) or np.any(covered[y0:y1, x0:x1] & local):
            raise ValueError("Texture patch counts or unique coverage disagree with the extension")
        expected = (sy+yy)*SIZE + sx+xx
        if not np.array_equal(lookup[y0+yy, x0+xx], expected):
            raise ValueError("Saved copy coordinates do not preserve 2-D translated source texture patches")
        covered[y0:y1, x0:x1] |= local
    if not np.array_equal(covered, extension):
        raise ValueError("Texture patches do not cover exactly this owner's synthetic extension")


def _requires_D_anchor_validation(metadata, record):
    """Current final policy requires anchors; old pending fixtures stay explicit.

    A declared anchor is always checked, including historical score branches.
    Those branches do not certify the current final-mask scoring policy.
    """
    scores = metadata.get("scores", {})
    placement = record.get("placement", {})
    return ((isinstance(scores, dict) and scores.get("aggregation_policy") == "final_visible_mask_source_confidence_v1")
            or (isinstance(placement, dict) and "D_boundary_anchor_validation" in placement))


def _D_anchor_claim_issues(record):
    """Check declared constraints only; raw-source completeness is separate."""
    placement = record.get("placement", {})
    claim = placement.get("D_boundary_anchor_validation") if isinstance(placement, dict) else None
    if not isinstance(claim, dict):
        return [{"code": "D_BOUNDARY_ANCHOR_REQUIRED", "message": "Current positive synthesis requires source ROI-boundary anchor provenance for every D contribution."}]
    good = (claim.get("policy") == "source_roi_D_anchor_all_within_output64_v1"
        and claim.get("anchor_boundary_band_px") == 64.0 and claim.get("required_fraction") == 1.0
        and claim.get("all_transformed_anchors_checked") is True
        and claim.get("source_anchor_completeness_requires_independent_source_validation") is True
        and _integer(claim.get("source_anchor_pixels")) and claim["source_anchor_pixels"] > 0
        and _integer(claim.get("transformed_anchor_pixels")) and claim["transformed_anchor_pixels"] > 0
        and _integer(claim.get("inside_band_pixels")) and claim["inside_band_pixels"] == claim["transformed_anchor_pixels"]
        and _finite_number(claim.get("inside_band_fraction")) and _close(claim["inside_band_fraction"], 1)
        and all(_finite_number(claim.get(k)) and 0 <= claim[k] <= 64 for k in (
            "minimum_radial_boundary_gap_pixels", "maximum_radial_boundary_gap_pixels", "mean_radial_boundary_gap_pixels")))
    if good:
        good = claim["minimum_radial_boundary_gap_pixels"] <= claim["mean_radial_boundary_gap_pixels"] <= claim["maximum_radial_boundary_gap_pixels"]
    return [] if good else [{"code": "D_BOUNDARY_ANCHOR_CLAIM", "message": "Every declared D source anchor must survive and lie inside the output circle within its64px radial band."}]


def _D_native_boundary_anchors(roi, selected):
    """Independent source geometry; never import producer anchor calculations."""
    if not (isinstance(roi, np.ndarray) and roi.dtype == np.bool_ and roi.shape == selected.shape
            and roi.any() and selected.any() and not (selected & ~roi).any()):
        raise ValueError("Source anchor verification requires the actual full native Boolean ROI containing every selected D pixel.")
    distance = ndimage.distance_transform_edt(np.pad(roi, ((1, 1), (1, 1)), constant_values=False))[1:-1, 1:-1]
    labels, count = ndimage.label(selected, np.ones((3, 3), np.uint8))
    anchors = np.zeros(selected.shape, dtype=bool)
    components = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        current_component = labels[box] == index
        local_distance = distance[box]
        minimum = float(local_distance[current_component].min())
        fallback = not np.any(current_component & (local_distance <= 32.0))
        threshold = minimum + 2.0 if fallback else 32.0
        local_anchor = current_component & (local_distance <= threshold)
        anchors[box] |= local_anchor
        components.append({"selected_D_component_id": index, "component_pixels": int(current_component.sum()),
            "anchor_pixels": int(local_anchor.sum()), "minimum_source_ROI_boundary_distance_px": minimum,
            "anchor_distance_threshold_px": threshold, "fallback_closest_component_band_used": fallback})
    definition = {"policy": "source_roi_D_anchor_all_within_output64_v1",
        "source_boundary_distance_method": "EDT of full native ROI with one zero padding pixel",
        "source_boundary_band_px": 32.0, "fallback_minimum_distance_plus_px": 2.0,
        "output_boundary_band_px": 64.0, "required_fraction": 1.0,
        "thresholds_are_implementation_choices": True, "connectivity": 8,
        "source_anchor_pixels": int(anchors.sum()), "selected_D_component_count": int(count),
        "components": components}
    return anchors, labels, definition


def _D_source_anchor_check(roi, selected, record):
    """Replay all source anchors and per-component survival, not just contact."""
    issues = _D_anchor_claim_issues(record)
    measured = {}
    try:
        anchors, labels, definition = _D_native_boundary_anchors(roi, selected)
        projected = _reconstruct_selected_factor(anchors, record)
        # Tracking original D IDs through the identical NN crop/resize proves
        # each component retains an anchor, even when another component survives.
        transform = record["placement"]["transform"]
        x0, y0, x1, y1 = transform["original_bbox_xyxy"]
        crop = (labels * anchors)[y0:y1, x0:x1]
        if _fine_D_rasterization(record) is not None:
            rendered_ids = _fine_D_render_crop(crop, record)
        else:
            scale = _scale(record["scale"])[0]
            height, width = crop.shape
            rows = _nearest_axis_indices(height, max(1, round(height * scale)))
            cols = _nearest_axis_indices(width, max(1, round(width * scale)))
            rendered_ids = crop[rows[:, None], cols[None, :]]
        surviving_ids = set(int(x) for x in np.unique(rendered_ids) if x)
        missing = sorted(set(range(1, definition["selected_D_component_count"] + 1)) - surviving_ids)
        y, x = np.nonzero(projected)
        gap = SIZE / 2 - np.hypot(x - (SIZE - 1) / 2, y - (SIZE - 1) / 2)
        inside = (gap >= 0) & (gap <= 64.0)
        measured = {"policy": definition["policy"], "source_anchor_pixels": int(anchors.sum()),
            "transformed_anchor_pixels": len(x), "anchor_boundary_band_px": 64.0,
            "required_fraction": 1.0, "inside_band_pixels": int(inside.sum()),
            "inside_band_fraction": float(inside.mean()),
            "minimum_radial_boundary_gap_pixels": float(gap.min()),
            "maximum_radial_boundary_gap_pixels": float(gap.max()),
            "mean_radial_boundary_gap_pixels": float(gap.mean()),
            "source_anchor_definition": definition,
            "source_components_without_surviving_anchor": missing}
        if not inside.all():
            issues.append({"code": "D_SOURCE_ANCHOR_NOT_AT_BOUNDARY", "message": "Some independently reconstructed source ROI-boundary anchors lie deeper than64px inside the output circle; minimal D contact is insufficient."})
        if missing:
            issues.append({"code": "D_SOURCE_COMPONENT_ANCHOR_LOST", "message": "Resize removed every boundary anchor from one or more selected native D components."})
        claim = record.get("placement", {}).get("D_boundary_anchor_validation")
        if isinstance(claim, dict) and any(not _structured_evidence_matches(claim.get(k), value)
                for k, value in measured.items() if k != "source_components_without_surviving_anchor"):
            issues.append({"code": "D_SOURCE_ANCHOR_EVIDENCE_MISMATCH", "message": "Declared D anchor definition or output statistics differ from full native ROI and source-mask reconstruction."})
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        issues.append({"code": "D_SOURCE_ANCHOR_RECONSTRUCTION", "message": str(error)})
    return {"status": "FAIL" if issues else "PASS", "issues": issues, "measurement": measured,
            "source_ROI_used_in_full_native_frame": True,
            "source_anchor_selection_independent_of_producer": True}


def _companion_score_checks(metadata, *, masks=None, roi=None):
    """Validate one explicit policy; absence never selects an automatic default."""
    issues = []

    def problem(code, message, factor=None):
        issue = {"code": code, "message": message}
        if factor is not None:
            issue["factor"] = factor
        issues.append(issue)

    scores = metadata.get("scores")
    scores = scores if isinstance(scores, dict) else {}
    policy = scores.get("aggregation_policy")
    if policy == "final_visible_mask_source_confidence_v1":
        return _final_score_metadata_checks(metadata, masks, roi)
    if policy not in ("whole_source_sum_cap1", "whole_source_mean"):
        problem("SCORE_AGGREGATION_POLICY", "An explicit supported whole-factor score aggregation policy is required; no default is selected.")
        return issues
    contributions = metadata.get("contributions")
    if isinstance(contributions, list) and any(
            isinstance(r, dict) and r.get("source_selected_pixels") != r.get("source_full_mask_pixels")
            for r in contributions):
        problem("SCORE_COMPONENT_POLICY_UNRESOLVED", "Partial factor layers now contain selected whole components; the former whole-layer source-score aggregation cannot label them. A component-aware score policy is still required.")
        return issues
    if scores.get("label_policy") != "companion_whole_factor_score_aggregation":
        problem("LABEL_POLICY", "Positive full-factor labels require companion_whole_factor_score_aggregation.")
    factors, contributions = metadata.get("factors"), metadata.get("contributions")
    factors = factors if isinstance(factors, dict) else {}
    contributions = contributions if isinstance(contributions, list) else []
    values = scores.get("factor_scores")
    values = values if isinstance(values, dict) else {}
    if set(factors) != set(FACTORS) or set(values) != set(FACTORS):
        problem("FACTOR_SCORE_KEYS", "All four factor aggregate records and final factor scores are required.")
    expected_values = {}
    for factor in FACTORS:
        records = [r for r in contributions if isinstance(r, dict) and r.get("factor") == factor]
        source_values = [r.get("source_score") for r in records]
        if not all(_finite_number(v) and 0 <= v <= 1 for v in source_values):
            problem("CONTRIBUTION_SCORE_VALUE", "Every contribution source score must be finite and in [0,1].", factor)
            continue
        total, count = math.fsum(source_values), len(records)
        expected = min(1.0, total) if policy == "whole_source_sum_cap1" else (total / count if count else 0.0)
        expected_values[factor] = expected
        aggregate = factors.get(factor, {})
        aggregate = aggregate if isinstance(aggregate, dict) else {}
        for name in ("source_score_sum", "pre_cap_sum"):
            if not (_finite_number(aggregate.get(name)) and _close(aggregate[name], total)):
                problem("SOURCE_SCORE_SUM", name + " must equal the full, uncapped sum of the contribution source scores.", factor)
        if not _integer(aggregate.get("contribution_count")) or aggregate["contribution_count"] != count:
            problem("CONTRIBUTION_COUNT", "contribution_count must equal the number of complete source-factor contributions.", factor)
        capped = policy == "whole_source_sum_cap1" and total > 1.0
        if not isinstance(aggregate.get("capped"), bool) or aggregate["capped"] != capped:
            problem("SCORE_CAPPED_FLAG", "capped must record whether the selected cap1 policy reduced the uncapped sum.", factor)
        if not all(_finite_number(v) and 0 <= v <= 1 and _close(v, expected) for v in (aggregate.get("score"), values.get(factor))):
            problem("COMPANION_AGGREGATE_SCORE", "Factor score must follow the explicit policy using already confidence-adjusted source scores without another confidence multiplier.", factor)
    if set(expected_values) == set(FACTORS):
        total = math.fsum(WEIGHTS[f] * expected_values[f] for f in FACTORS)
        for name, expected in (("weighted_sum", total), ("weighted_sum_normalized_by_fixed_maximum", total / WEIGHTED_MAXIMUM)):
            if not (_finite_number(scores.get(name)) and _close(scores[name], expected)):
                problem("WEIGHTED_SUM", name + " must use the unchanged fixed weights and fixed maximum.")
    return issues


def _source_component_closure(native, primary):
    """Whole primary layer seeds overlap-connected complete8-connected regions.

    Connectivity is computed separately in each original factor layer. A distant
    component of a companion factor does not join merely because that factor is
    already represented. Cross-factor contact requires actual shared pixels.
    """
    labels = {f: ndimage.label(native[f], structure=np.ones((3, 3), dtype=np.uint8))[0] for f in FACTORS}
    selected = {f: np.zeros(native[f].shape, dtype=bool) for f in FACTORS}
    selected[primary] = native[primary].copy()
    component_ids = {f: set() for f in FACTORS}
    component_ids[primary] = set(int(v) for v in np.unique(labels[primary]) if v)
    union = native[primary].copy()
    while True:
        changed = False
        for factor in FACTORS:
            touched = set(int(v) for v in np.unique(labels[factor][union]) if v)
            added = touched - component_ids[factor]
            if added:
                complete = np.isin(labels[factor], list(added))
                selected[factor] |= complete
                union |= complete
                component_ids[factor].update(added)
                changed = True
        if not changed:
            break
    return selected, {f: sorted(values) for f, values in component_ids.items()}


def _nearest_axis_indices(source_size, target_size):
    """Replay Pillow NEAREST's double-precision coordinate stepping.

    Exact rational floor((i+.5)*source/target) differs at some integer boundary
    ties after floating-point accumulation. Do not replace this recurrence with
    vectorized multiplication, rational integer division, or a rounding epsilon.
    """
    step = float(source_size) / float(target_size)
    position = step * 0.5
    indices = np.empty(target_size, dtype=np.int64)
    for output_index in range(target_size):
        indices[output_index] = int(position)
        position += step
    return indices


def _structured_evidence_matches(actual, expected):
    """Compare an entire JSON evidence tree, permitting only float roundoff."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(actual) == set(expected)
                and all(_structured_evidence_matches(actual[k], expected[k]) for k in expected))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_structured_evidence_matches(a, e) for a, e in zip(actual, expected)))
    if isinstance(expected, bool) or expected is None:
        return actual is expected
    if isinstance(expected, Integral):
        return isinstance(actual, Integral) and not isinstance(actual, (bool, np.bool_)) and actual == expected
    if _finite_number(expected):
        return _finite_number(actual) and _close(actual, expected)
    return type(actual) is type(expected) and actual == expected


def _selected_component_score_checks(jobs, by_id, source_rois, scoring_contract, scoring_contract_ref):
    """Recompute from trusted native inputs, independently of generated evidence.

    Geometry/source transformation is separately checked above. This check reuses
    the explicit versioned source formula implementation; it is not a second
    independently implemented skeleton or source-score formula.
    """
    from .component_scores import selected_component_score

    issues, measurements = [], {}

    def problem(code, message, record=None):
        item = {"code": code, "message": message}
        if record is not None:
            item.update(contribution_id=record["contribution_id"], factor=record["factor"])
        issues.append(item)

    if not isinstance(source_rois, Mapping) or not isinstance(scoring_contract, dict) or not isinstance(scoring_contract_ref, dict):
        problem("COMPONENT_SCORE_INPUTS_REQUIRED", "Version2 source-score checks require raw-pin-verified native source ROIs, the fixed scoring contract JSON, and its original raw reference.")
        return {"status": "FAIL", "issues": issues, "measurements": measurements}
    if not all(k in scoring_contract_ref for k in ("path", "sha256", "bytes")):
        problem("COMPONENT_SCORE_CONTRACT_REF", "Verified scoring-contract raw reference must contain path, SHA256, and byte count.")
    if {record["contribution_id"] for record, _, _, _ in jobs} != set(by_id):
        problem("COMPONENT_SCORE_INCOMPLETE_INPUTS", "Every declared contribution requires accepted native source masks before source-score verification.")
    for record, row, full, selected in jobs:
        cid = record["contribution_id"]
        roi = source_rois.get(row["collection"] + "/" + row["id"])
        if not (isinstance(roi, np.ndarray) and roi.dtype == np.bool_ and roi.shape == full.shape):
            problem("COMPONENT_SCORE_ROI", "Native source ROI must be Boolean and match the accepted full mask frame.", record)
            continue
        if record.get("source_score_contract_ref") != scoring_contract_ref:
            problem("COMPONENT_SCORE_CONTRACT_REF", "Contribution source-score contract reference differs from the caller's verified raw pin.", record)
        source_meta = row.get("source_metadata", {})
        resolved_c = source_meta.get("uncertainty_resolution", {}).get("resolved_factors", {}).get("C")
        if record["factor"] == "C" and row.get("collection") == "Frozen" and not resolved_c:
            source_ref = source_meta.get("scoring_contract_ref", {})
            same_pin = lambda ref: isinstance(ref, dict) and all(ref.get(k) == scoring_contract_ref.get(k) for k in ("path", "sha256", "bytes"))
            # Resolving only G replaces the row-level contract while retaining
            # unchanged numeric C under the pinned previous contract. Do not
            # mistake that valid factor-specific lineage for a C-policy change.
            revision = source_meta.get("uncertainty_resolution", {})
            previous_c = revision.get("previous_factor_scores", {}).get("C")
            current_c = row.get("primary_scores", {}).get("factor_scores", {}).get("C")
            inherited_c = (set(revision.get("resolved_factors", {})) == {"G"}
                and same_pin(revision.get("previous_scoring_contract_ref"))
                and revision.get("previous_score_available", {}).get("C") is True
                and _finite_number(previous_c) and previous_c == current_c
                and revision.get("previous_factor_authority", {}).get("C")
                    == source_meta.get("factor_authority", {}).get("C"))
            if not (same_pin(source_ref) or inherited_c):
                problem("COMPONENT_SCORE_CONTRACT_AUTHORITY", "Unchanged Frozen C must bind the exact fixed contract directly or through preserved C score/authority and the previous contract of a G-only uncertainty revision.", record)
        try:
            expected = selected_component_score(row, roi, record["factor"], full, selected,
                scoring_contract=scoring_contract)
        except (ValueError, TypeError, KeyError, IndexError) as error:
            problem("COMPONENT_SCORE_REMEASUREMENT", "Accepted source policy could not be reproduced: " + str(error), record)
            continue
        score = record.get("selected_source_score")
        if not (_finite_number(score) and _close(score, expected["selected_source_score"])):
            problem("SELECTED_SOURCE_SCORE_MISMATCH", "Selected source score differs from native selected-component remeasurement under the accepted source policy.", record)
        if not _structured_evidence_matches(record.get("component_score_evidence"), expected):
            problem("COMPONENT_SCORE_EVIDENCE_MISMATCH", "Saved component-score evidence differs from full recomputation, including component identities, source ROI, confidence, features, and source policy.", record)
        measurements[cid] = expected
    return {"status": "FAIL" if issues else "PASS", "issues": issues, "measurements": measurements}


def _final_score_metadata_checks(metadata, masks, roi):
    """Check final numeric metadata and actual mask geometry, not source trust."""
    issues = []

    def problem(code, message, factor=None):
        item = {"code": code, "message": message}
        if factor is not None:
            item["factor"] = factor
        issues.append(item)

    scores = metadata.get("scores", {})
    values = scores.get("factor_scores", {})
    if scores.get("label_policy") != "final_visible_mask_score_recalculation":
        problem("LABEL_POLICY", "The selected final-mask policy requires final_visible_mask_score_recalculation.")
    if not isinstance(values, dict) or set(values) != set(FACTORS) or not all(_finite_number(v) and 0 <= v <= 1 for v in values.values()):
        problem("FACTOR_SCORE_VALUE", "Final factor scores must be exactly four finite values in [0,1].")
        values = values if isinstance(values, dict) else {}
    else:
        total = math.fsum(WEIGHTS[f] * values[f] for f in FACTORS)
        for name, expected in (("weighted_sum", total), ("weighted_sum_normalized_by_fixed_maximum", total/WEIGHTED_MAXIMUM)):
            if not (_finite_number(scores.get(name)) and _close(scores[name], expected)):
                problem("WEIGHTED_SUM", name + " must use the unchanged fixed weights and fixed maximum.")
    evidence = metadata.get("final_score_evidence")
    if not isinstance(evidence, dict) or evidence.get("policy") != "final_visible_mask_source_confidence_v1":
        problem("FINAL_SCORE_EVIDENCE", "Final-score evidence must identify the selected final-mask policy.")
        return issues
    if not (isinstance(masks, Mapping) and set(masks) == set(FACTORS)
            and isinstance(roi, np.ndarray) and roi.dtype == np.bool_ and roi.ndim == 2 and roi.any()):
        problem("FINAL_SCORE_GEOMETRY_REQUIRED", "Actual masks and ROI are required for final-score geometry validation.")
        return issues
    roi_pixels = int(roi.sum())
    if evidence.get("ROI_pixels") != roi_pixels or evidence.get("frame_shape_hw") != list(roi.shape):
        problem("FINAL_SCORE_ROI", "Final score evidence must use actual output ROI pixels and output frame.")
    if not _structured_evidence_matches(evidence.get("fixed_weights"), WEIGHTS) or not (_finite_number(evidence.get("fixed_weight_maximum")) and _close(evidence["fixed_weight_maximum"], WEIGHTED_MAXIMUM)):
        problem("FINAL_SCORE_WEIGHTS", "Final-score evidence must preserve the fixed weights and maximum.")
    if evidence.get("final_geometry_remeasured") is not True or evidence.get("source_scores_modified") is not False:
        problem("FINAL_SCORE_SCOPE", "Final-mask remeasurement must not claim to modify accepted source scores.")
    records = evidence.get("factor_measurements", {})
    if not isinstance(records, dict) or set(records) != set(FACTORS):
        problem("FINAL_SCORE_FACTOR_EVIDENCE", "Final-score evidence must include all four factor measurements.")
        return issues
    aggregate = metadata.get("factors", {})
    aggregate = aggregate if isinstance(aggregate, dict) else {}
    for factor in FACTORS:
        mask = masks[factor]
        record = records[factor]
        if not (isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == roi.shape and isinstance(record, dict)):
            problem("FINAL_SCORE_FACTOR_EVIDENCE", "Each final factor needs a Boolean output mask and measurement dictionary.", factor)
            continue
        labels, count = ndimage.label(mask, np.ones((3, 3), np.uint8))
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        components = []
        for cid, bounds in enumerate(ndimage.find_objects(labels), 1):
            yy, xx = bounds
            components.append({"component_id": cid, "visible_pixels": int(sizes[cid]),
                "bbox_xyxy": [xx.start, yy.start, xx.stop, yy.stop]})
        pixels, area = int(mask.sum()), int(mask.sum())/roi_pixels
        expected_geometry = {"visible_pixels": pixels, "ROI_pixels": roi_pixels, "component_count": int(count),
            "connectivity": 8, "area_ratio": area, "components": components}
        if not all(_structured_evidence_matches(record.get(k), v) for k, v in expected_geometry.items()):
            problem("FINAL_SCORE_MASK_GEOMETRY", "Final-score pixels, area, component count, and boxes must match the actual final mask.", factor)
        factor_aggregate = aggregate.get(factor, {})
        factor_aggregate = factor_aggregate if isinstance(factor_aggregate, dict) else {}
        if not all(_finite_number(v) and _finite_number(values.get(factor)) and _close(v, values[factor]) for v in (record.get("score"), factor_aggregate.get("score"))):
            problem("FINAL_SCORE_FACTOR_VALUE", "Aggregate factor and evidence scores must equal the final score vector.", factor)
        if factor == "F":
            bonus = area * (1-area) * (1-1/count) if count else 0.0
            if not (_finite_number(record.get("score")) and _close(record["score"], area+bonus)
                    and _finite_number(record.get("count_bonus")) and _close(record["count_bonus"], bonus)):
                problem("FINAL_F_SCORE", "Final F must use actual ROI occupancy and actual8-connected region count.", factor)
        if factor in ("F", "G", "D"):
            regions = record.get("source_confidence_regions")
            if not isinstance(regions, list) or any(not isinstance(r, dict) for r in regions):
                problem("FINAL_CONFIDENCE_REGIONS", "Final F/G/D score requires explicit source confidence regions.", factor)
                continue
            if not all(_integer(r.get("visible_pixels")) and r["visible_pixels"] > 0 and _finite_number(r.get("confidence")) and 0 <= r["confidence"] <= 1 for r in regions):
                problem("FINAL_CONFIDENCE_REGIONS", "Source confidence regions require positive pixel counts and confidence in[0,1].", factor)
                continue
            weighted = math.fsum(r["visible_pixels"]*r["confidence"] for r in regions)
            if sum(r["visible_pixels"] for r in regions) != pixels or not (_finite_number(record.get("confidence_weighted_pixels")) and _close(record["confidence_weighted_pixels"], weighted)):
                problem("FINAL_CONFIDENCE_PIXEL_SUM", "Confidence-region counts and weighted pixels must match the actual factor total.", factor)
            if factor == "F" and any(r["confidence"] != 1 for r in regions):
                problem("FINAL_F_CONFIDENCE", "The accepted positive F source policy has explicit confidence1.", factor)
            if factor in ("G", "D") and not (_finite_number(record.get("score")) and _close(record["score"], weighted/roi_pixels)):
                problem("FINAL_AREA_CONFIDENCE_SCORE", "Final G/D score must equal confidence-weighted final pixels divided by actual final ROI pixels.", factor)
        if factor == "C":
            entries = record.get("component_confidences")
            if not isinstance(entries, list) or len(entries) != count or any(not isinstance(r, dict) for r in entries):
                problem("FINAL_C_CONFIDENCE", "Final C confidence entries must cover its actual connected components.", factor)
                continue
            if any(not _structured_evidence_matches({k: e.get(k) for k in c}, c) for e, c in zip(entries, components)) or not all(_finite_number(e.get("confidence")) and 0 <= e["confidence"] <= 1 for e in entries):
                problem("FINAL_C_CONFIDENCE", "Final C component identities and explicit confidence values are inconsistent.", factor)
                continue
            mean = math.fsum(e["confidence"] for e in entries)/count if count else 0.0
            q95 = record.get("q95")
            if not isinstance(q95, dict):
                problem("FINAL_C_GEOMETRY", "Final C must record its fixed four-feature reference scales.", factor)
                continue
            try:
                from .component_scores import _c_geometry
                g, details = _c_geometry(mask, roi_pixels, {k: {"q95": v} for k, v in q95.items()})
            except (ValueError, KeyError, TypeError) as error:
                problem("FINAL_C_GEOMETRY", str(error), factor)
                continue
            bonus = g*(1-g)*(1-1/count) if count else 0.0
            expected = {**details, "count_bonus": bonus, "count_adjusted_geometry_score": g+bonus,
                "mean_component_confidence": mean, "score": (g+bonus)*mean}
            if not all(_structured_evidence_matches(record.get(k), v) for k, v in expected.items()):
                problem("FINAL_C_SCORE", "Final C geometry, count bonus and mean component confidence must reproduce its final score.", factor)
    return issues


def _final_source_score_checks(metadata, source_rows, source_masks, source_rois, contribution_masks, scoring_contract,
                                synthetic_extensions=None, extension_masks=None, extension_source_flat_indices=None,
                                gap_completion=None, gap_pre_fill_valid=None, gap_source_flat_indices=None, gap_pre_fill_masks=None):
    """Reconstruct confidence from pinned source data before final score replay."""
    from .confidence_inputs import build_final_score_inputs_from_sources
    from .final_scoring import final_mask_scores

    masks = {f: np.zeros((SIZE, SIZE), dtype=bool) for f in FACTORS}
    for record in metadata["contributions"]:
        masks[record["factor"]] |= contribution_masks[record["contribution_id"]]
    for extension in (extension_masks or {}).values():
        masks["D"] |= extension
    roi = _expected_circle()
    if gap_completion is not None:
        targets = np.flatnonzero(roi & ~gap_pre_fill_valid)
        for f in FACTORS:masks[f].ravel()[targets] = masks[f].ravel()[gap_source_flat_indices]
    try:
        c_confidence, factor_confidence = build_final_score_inputs_from_sources(
            source_rows, source_masks, source_rois, metadata["contributions"], contribution_masks, masks, roi,
            synthetic_extensions=synthetic_extensions, extension_masks=extension_masks,
            extension_source_flat_indices=extension_source_flat_indices,
            gap_completion=gap_completion, gap_pre_fill_valid=gap_pre_fill_valid,
            gap_source_flat_indices=gap_source_flat_indices, gap_pre_fill_masks=gap_pre_fill_masks)
        reconstructed = final_mask_scores(masks, roi, c_confidence, factor_confidence, scoring_contract)
    except (ValueError, KeyError, TypeError, IndexError) as error:
        return [{"code": "FINAL_SOURCE_SCORE_RECONSTRUCTION", "message": "Final score/confidence reconstruction from accepted originals failed: " + str(error)}]
    issues = []
    if not _structured_evidence_matches(metadata.get("scores"), reconstructed["scores"]):
        issues.append({"code": "FINAL_SOURCE_SCORES_MISMATCH", "message": "Final scores differ from output-mask scoring using confidence reconstructed from accepted originals."})
    if not _structured_evidence_matches(metadata.get("final_score_evidence"), reconstructed["evidence"]):
        issues.append({"code": "FINAL_SOURCE_SCORE_EVIDENCE_MISMATCH", "message": "Final-score evidence differs from source-reconstructed confidence, fixed scales, final masks, and final ROI."})
    issues.extend(_final_score_metadata_checks(metadata, masks, roi))
    return issues


def _selected_component_resize_survival(selected, record):
    """Check component identity survival before lossless rigid transforms.

    Union source replay already validates crop/resize dimensions and absence of
    canvas/ROI clipping. Labels let this check every selected component in one
    resize, without rendering a full output frame once per component.
    """
    labels, count = ndimage.label(selected, np.ones((3, 3), np.uint8))
    transform = record["placement"]["transform"]
    x0, y0, x1, y1 = transform["original_bbox_xyxy"]
    crop = labels[y0:y1, x0:x1]
    if _fine_D_rasterization(record) is not None:
        resized_labels = _fine_D_render_crop(crop, record)
    else:
        scale = _scale(record["scale"])[0]
        h, w = crop.shape
        nh, nw = max(1, round(h*scale)), max(1, round(w*scale))
        resized_labels = crop[_nearest_axis_indices(h, nh)[:, None], _nearest_axis_indices(w, nw)[None, :]]
    surviving = sorted(int(x) for x in np.unique(resized_labels) if x)
    lost = sorted(set(range(1, count+1)) - set(surviving))
    return {"source_component_count": int(count), "surviving_component_ids": surviving,
        "lost_component_ids": lost, "every_selected_component_survives": not lost}
