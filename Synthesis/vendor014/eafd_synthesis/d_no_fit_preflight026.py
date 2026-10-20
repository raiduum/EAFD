"""Pinned, bounded D no-fit proof checked before decoding a selected donor.

This is an exclusion only for the frozen 2048 px first-D placement search. It
does not remove a donor from the catalog or assert global geometric
impossibility. Any unproved donor follows the ordinary placement path.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path

from .catalog import canonical_sha, file_ref, resolve_ref
from .placement import PlacementError


# The complete candidate026 83-donor PASS report is a byte-pinned authority. Partial donor
# records and a merely present report file cannot authorize any exclusion.
EXPECTED_REPORT_SHA256 = "2850e4b77ba075c8a043632fe5ce8f49ea84f80007bba8309e0c644948ec3cc5"
EXPECTED_BINDING_SHA256 = "eb9c09414ec8e0c3d0277c34665491217402bc29b0a8a92bcaa7be2cad7fee30"
EXPECTED_REFERENCE025_REPORT_SHA256 = "7051044b7e970d07817b89c5d341fd696539687014fed427e8c7039f76821848"
EXPECTED_REFERENCE023_REPORT_SHA256 = "760f00b4d5223f02e4ca82445034d44a4f0e3ad658907f790dc7e18a43923ff8"
EXPECTED_CATALOG_CANONICAL_SHA256 = "ca631efa5eb71702e4f0fca5edce7541dfcfa0ccba9802cdc735f06ac0b4a216"
EXPECTED_SOURCE_MANIFEST_SHA256 = "59f8c7b91c9b39b65fb92e3cb7a0519bef0cadef24d847a7a284a7cd0dc765ac"
EXPECTED_REFERENCE_PLACEMENT_SHA256 = "d5ca547cbb3f65f07e39705776fee2becaaa5b766c52febba2006f38a38ce0ac"
EXPECTED_CURRENT_PLACEMENT_SHA256 = EXPECTED_REFERENCE_PLACEMENT_SHA256
EXPECTED_ADAPTER_SHA256 = "c4c15aed3922fb1f5134f5fd03cfede763ec5fe56d4c921e68d443e7d375d38b"
EXPECTED_CATALOG_CODE_SHA256 = "16baac5a5ca17091a0672090f56ae7af34c2a440bde9f8f903b0e177a1ecc57a"

_PROOF_DIR = Path(__file__).with_name("proof_D_no_fit026")
_MEMO = {}
_VERIFIED_SOURCES = set()


class DNoFitProofError(RuntimeError):
    """Missing, changed, or mismatched proof: abort instead of assuming no-fit."""


def _need(ok, message):
    if not ok:
        raise DNoFitProofError("D_NO_FIT_PROOF026: " + message)


def _pinned_json(path, digest):
    _need(len(digest) == 64, "final proof SHA-256 pin is not installed")
    _need(path.is_file() and not path.is_symlink(), "missing/linked proof " + path.name)
    raw = path.read_bytes()
    _need(hashlib.sha256(raw).hexdigest() == digest, "changed proof " + path.name)
    return json.loads(raw), len(raw)


def _ref_equal(a, b):
    return isinstance(a, dict) and isinstance(b, dict) and all(a.get(k) == b.get(k) for k in ("path", "sha256", "bytes"))


def _source_refs(row):
    return {
        "original_ref": row["original_ref"],
        "ROI_ref": row["ROI_ref"],
        "metadata_ref": row["portable_metadata_ref"],
        "all_CFGD_mask_refs": {f: row["factor_score_evidence"][f]["mask_ref"] for f in "CFGD"},
    }


def _check_source_row(bundle, report_row):
    key = report_row["key"]
    _need(key in bundle.rows, "proof donor absent from active bundle: " + key)
    current = bundle.rows[key]
    _need(current["id"] == report_row["donor_id"], "donor identity mismatch: " + key)
    old = report_row["source_refs"]
    now = _source_refs(current)
    for field in ("original_ref", "ROI_ref", "metadata_ref"):
        _need(_ref_equal(old[field], now[field]), "source ref mismatch: " + key + "/" + field)
    _need(set(old["all_CFGD_mask_refs"]) == set("CFGD"), "incomplete mask refs: " + key)
    for f in "CFGD":
        _need(_ref_equal(old["all_CFGD_mask_refs"][f], now["all_CFGD_mask_refs"][f]),
              "source mask ref mismatch: " + key + "/" + f)


def _validate_policy(current, reference):
    _need(isinstance(current, dict) and isinstance(reference, dict), "placement policy is not a mapping")
    # The only new search control acts on C/F/G after legacy miss; D is first
    # and does not enter that fallback. Any other policy drift invalidates QA.
    extra = set(current) - set(reference)
    _need(extra <= {"coarse_cfg_fallback023"}, "unproved D placement policy extension")
    _need(set(reference) <= set(current), "missing frozen D placement policy key")
    _need(all(current[k] == reference[k] and type(current[k]) is type(reference[k]) for k in reference),
          "D placement policy changed")
    if "coarse_cfg_fallback023" in current:
        _need(type(current["coarse_cfg_fallback023"]) is bool, "invalid coarse CFG fallback control")


def _validate_and_index(bundle, catalog, config):
    binding, binding_bytes = _pinned_json(_PROOF_DIR / "binding.json", EXPECTED_BINDING_SHA256)
    report, _ = _pinned_json(_PROOF_DIR / "report.json", EXPECTED_REPORT_SHA256)
    _need(binding.get("schema") == "eafd.D_empty_circle_feasibility026.binding.v1", "binding schema changed")
    _need(report.get("schema") == "eafd.D_empty_circle_feasibility026.QA.v1", "report schema changed")
    _need(report.get("status") == "PASS_BOUNDED_D_FEASIBILITY_026" and report.get("checked_donors") == 83
          and report.get("error_donors") == [] and binding.get("pilot_only") is False
          and binding.get("generated_samples") == 0 and binding.get("CPU_only") is True,
          "full 83-donor proof did not pass")
    _need(report.get("status_mismatches") == []
          and report.get("no_fit_set_delta") == {"new_026": [], "lost_026": []}
          and report.get("reference025_no_fit_count") == 32
          and report.get("status_mismatches025") == []
          and report.get("reference025_ref", {}).get("sha256") == EXPECTED_REFERENCE025_REPORT_SHA256
          and report.get("reference023_no_fit_count") == 32
          and report.get("reference023_ref", {}).get("sha256") == EXPECTED_REFERENCE023_REPORT_SHA256,
          "026 proof does not match the complete 023 bounded D table")
    _need(report.get("binding_ref", {}).get("sha256") == EXPECTED_BINDING_SHA256
          and report["binding_ref"].get("bytes") == binding_bytes, "report/binding pin mismatch")
    refs = binding.get("refs", {})
    expected_refs = {
        "run_binding": "3a9a602b71ddc8e0fd984188ec41abd0c6d168f8e66366ec41fd628766f06e37",
        "catalog": "e75508be31f53f2f67a94b7a9ec7fee07284b23ab24f10f949bf729904e3192a",
        "source_manifest": EXPECTED_SOURCE_MANIFEST_SHA256,
        "helper": "887a6e12974677f8e444d9981f596670f6af221c9551fec33546f3c7ad443633",
        "placement": EXPECTED_REFERENCE_PLACEMENT_SHA256,
        "adapter": EXPECTED_ADAPTER_SHA256,
        "reference_report023": EXPECTED_REFERENCE023_REPORT_SHA256,
        "reference_report025": EXPECTED_REFERENCE025_REPORT_SHA256,
        "catalog_code": EXPECTED_CATALOG_CODE_SHA256,
    }
    _need(set(refs) == set(expected_refs) and all(refs[k].get("sha256") == v for k, v in expected_refs.items()),
          "reference source/code authority changed")
    _need(file_ref(Path(__file__).with_name("placement.py"))["sha256"] == EXPECTED_CURRENT_PLACEMENT_SHA256,
          "current bounded D placement implementation changed")
    _need(file_ref(Path(__file__).resolve().parents[2] / "d_fine_cache024.py")["sha256"] == EXPECTED_ADAPTER_SHA256,
          "current bounded D fine-cache adapter changed")
    _need(file_ref(Path(__file__).with_name("catalog.py"))["sha256"] == EXPECTED_CATALOG_CODE_SHA256,
          "current catalog implementation changed")
    _need(bundle.manifest_ref.get("sha256") == EXPECTED_SOURCE_MANIFEST_SHA256
          and bundle.manifest_ref.get("bytes") == refs["source_manifest"].get("bytes")
          and catalog.get("bundle_manifest_sha256") == EXPECTED_SOURCE_MANIFEST_SHA256,
          "active source bundle differs from proof")
    _need(canonical_sha(catalog) == EXPECTED_CATALOG_CANONICAL_SHA256, "active catalog differs from proof")
    _need(catalog.get("schema") == "eafd.whole_factor_catalog.v2" and catalog.get("size") == 2048
          and catalog.get("component_subselection") is False
          and catalog.get("max_source_cross_factor_overlap") is None
          and catalog.get("source_companion_policy") == "whole_component_overlap_closure",
          "catalog source/selection policy differs")
    _need(binding.get("placement_policy_sha256") == canonical_sha(binding.get("placement_policy")),
          "proof placement policy digest differs")
    _validate_policy(config["placement"], binding["placement_policy"])
    _need(binding.get("reference_seeds") == [0, 177, 20261013019], "reference rejection seeds changed")
    versions = binding.get("library_versions", {})
    _need(set(versions) == {"numpy", "scipy", "Pillow"}
          and all(importlib.metadata.version(k) == v for k, v in versions.items()),
          "raster/math runtime version differs from proof")

    selected = binding.get("selected_donors")
    eligible = catalog.get("eligible", {}).get("D", [])
    info = {(r["key"], r["factor"]): r for r in catalog["rows"]}
    _need(len(info) == len(catalog["rows"]) and len(eligible) == 83 and len(selected) == 83,
          "catalog D donor set or row identity changed")
    _need(selected == [[k, info[k, "D"]["donor_id"]] for k in eligible], "proof D donor order differs")
    rows = report.get("rows", [])
    _need(len(rows) == 83 and len({r["key"] for r in rows}) == 83, "incomplete/duplicate report rows")
    _need({r["key"] for r in rows} == set(eligible), "proof rows differ from eligible D donors")
    nofit = {}
    for r in rows:
        key = r["key"]
        _check_source_row(bundle, r)
        _need(r["donor_id"] == info[key, "D"]["donor_id"]
              and r["included_factors"] == sorted(info[key, "D"]["included_factors"]),
              "D component-bundle membership changed: " + key)
        status = r["status"]
        _need(status in ("NO_FIT_BOUNDED_EMPTY_CIRCLE", "NOT_PROVEN_NO_FIT"),
              "unknown/unresolved proof row status: " + key)
        if status == "NO_FIT_BOUNDED_EMPTY_CIRCLE":
            checks = r.get("original_find_multiple_seed_checks", [])
            legacy = r.get("exhaustive_legacy", {})
            _need(r.get("feasible_witness") is None and r.get("no_geometry_or_mask_constraints_relaxed") is True
                  and r.get("generated_sample") is False and legacy.get("orientations_per_scale") == 8
                  and legacy.get("no_whole_scale_enclosing_circle_short_circuit") is True
                  and [x.get("seed") for x in checks] == binding["reference_seeds"]
                  and all(x.get("result") == "ORIGINAL_FIND_REJECTED" for x in checks),
                  "incomplete bounded no-fit proof: " + key)
            nofit[key] = r
    _need(report.get("no_fit_count") == len(nofit)
          and report.get("no_fit_donors") == sorted(r["donor_id"] for r in nofit.values())
          and report.get("not_proven_no_fit_count") == 83 - len(nofit)
          and report.get("original_find_checks") == 3 * len(nofit), "proof aggregate counts differ")
    return nofit


def precheck_selected_d(bundle, catalog, picked, config):
    """Raise retryable placement failure only for a proved selected D donor.

    The caller has already drawn the same D/F/G/C keys and run cheap area/score
    gates; this function consumes no RNG and never changes the eligible pool.
    """
    _need(isinstance(picked, dict) and "D" in picked, "selected combination lacks D")
    cache_key = (id(bundle), id(catalog), canonical_sha(config["placement"]))
    cached = _MEMO.get(cache_key)
    if cached is None or cached[0] is not bundle or cached[1] is not catalog:
        cached = (bundle, catalog, _validate_and_index(bundle, catalog, config))
        _MEMO[cache_key] = cached
    nofit = cached[2]
    key = picked["D"]
    if key not in nofit:
        return False
    # In contrast to asset() this hashes existing raw files without decoding
    # RGB/masks or constructing native components/geometry. Once per worker/D.
    source_key = (id(bundle), key)
    if source_key not in _VERIFIED_SOURCES:
        refs = nofit[key]["source_refs"]
        for ref in [refs["original_ref"], refs["ROI_ref"], refs["metadata_ref"],
                    *(refs["all_CFGD_mask_refs"][f] for f in "CFGD")]:
            try:
                resolve_ref(bundle.root, ref)
            except (OSError, ValueError) as exc:
                raise DNoFitProofError("D_NO_FIT_PROOF026: selected source bytes differ: " + key) from exc
        _VERIFIED_SOURCES.add(source_key)
    donor_id = nofit[key]["donor_id"]
    raise PlacementError(f"D donor {donor_id} cannot fit without clipping or overlap; "
                         "validated bounded empty-circle D proof table026 (before asset decode)")
