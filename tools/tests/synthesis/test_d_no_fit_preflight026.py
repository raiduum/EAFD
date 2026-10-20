"""D proof-table binding and pre-asset exclusion are fail-closed."""
import importlib.metadata
from pathlib import Path

import pytest
import numpy as np

from eafd_synthesis import d_no_fit_preflight026 as proof
from eafd_synthesis import engine
from eafd_synthesis.cfgd100_policy import retryable_geometry
from eafd_synthesis.placement import PlacementError


def _fixture(monkeypatch):
    reference = {"max_attempts": 128, "context_feather_px": 16,
                 "edge_band_px": 32, "allow_factor_overlap": False,
                 "d_fine_fit_enabled": True}
    donors = [[f"Frozen/k{i}", f"id{i}"] for i in range(83)]
    pin = {"path": "some/immutable/file", "sha256": "a" * 64, "bytes": 2}
    refs = {k: {"path": k, "sha256": v, "bytes": 1} for k, v in {
        "run_binding": "3a9a602b71ddc8e0fd984188ec41abd0c6d168f8e66366ec41fd628766f06e37",
        "catalog": "e75508be31f53f2f67a94b7a9ec7fee07284b23ab24f10f949bf729904e3192a",
        "source_manifest": proof.EXPECTED_SOURCE_MANIFEST_SHA256,
        "helper": "887a6e12974677f8e444d9981f596670f6af221c9551fec33546f3c7ad443633",
        "placement": proof.EXPECTED_REFERENCE_PLACEMENT_SHA256,
        "adapter": proof.EXPECTED_ADAPTER_SHA256,
        "reference_report023": proof.EXPECTED_REFERENCE023_REPORT_SHA256,
        "reference_report025": proof.EXPECTED_REFERENCE025_REPORT_SHA256,
        "catalog_code": proof.EXPECTED_CATALOG_CODE_SHA256,
    }.items()}
    refs["source_manifest"]["bytes"] = 1234
    binding = {"schema": "eafd.D_empty_circle_feasibility026.binding.v1", "refs": refs,
               "placement_policy": reference, "placement_policy_sha256": proof.canonical_sha(reference),
               "selected_donors": donors, "pilot_only": False, "generated_samples": 0,
               "CPU_only": True, "reference_seeds": [0, 177, 20261013019],
               "library_versions": {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "Pillow")}}
    catalog = {"schema": "eafd.whole_factor_catalog.v2", "size": 2048,
               "component_subselection": False, "max_source_cross_factor_overlap": None,
               "source_companion_policy": "whole_component_overlap_closure",
               "bundle_manifest_sha256": proof.EXPECTED_SOURCE_MANIFEST_SHA256,
               "eligible": {"D": [k for k, _ in donors]},
               "rows": [{"key": k, "donor_id": d, "factor": "D", "included_factors": ["D"]}
                        for k, d in donors]}

    class Bundle:
        root = Path("/fake/source")
        manifest_ref = {"sha256": proof.EXPECTED_SOURCE_MANIFEST_SHA256, "bytes": 1234}
        rows = {k: {"id": d, "original_ref": pin, "ROI_ref": pin,
                    "portable_metadata_ref": pin,
                    "factor_score_evidence": {f: {"mask_ref": pin} for f in "CFGD"}}
                for k, d in donors}

    rows = []
    for i, (k, d) in enumerate(donors):
        nofit = i < 32
        rows.append({"key": k, "donor_id": d,
                     "status": "NO_FIT_BOUNDED_EMPTY_CIRCLE" if nofit else "NOT_PROVEN_NO_FIT",
                     "included_factors": ["D"], "source_refs": {
                         "original_ref": pin, "ROI_ref": pin, "metadata_ref": pin,
                         "all_CFGD_mask_refs": {f: pin for f in "CFGD"}},
                     "feasible_witness": None if nofit else {"candidate": 1},
                     "no_geometry_or_mask_constraints_relaxed": True, "generated_sample": False,
                     "exhaustive_legacy": {"orientations_per_scale": 8,
                                           "no_whole_scale_enclosing_circle_short_circuit": True},
                     "original_find_multiple_seed_checks": [
                         {"seed": s, "result": "ORIGINAL_FIND_REJECTED"} for s in binding["reference_seeds"]
                     ] if nofit else []})
    report = {"schema": "eafd.D_empty_circle_feasibility026.QA.v1",
              "status": "PASS_BOUNDED_D_FEASIBILITY_026", "checked_donors": 83,
              "binding_ref": {"sha256": proof.EXPECTED_BINDING_SHA256, "bytes": 100},
              "reference023_ref": {"sha256": proof.EXPECTED_REFERENCE023_REPORT_SHA256},
              "reference023_no_fit_count": 32, "status_mismatches": [],
              "reference025_no_fit_count": 32, "status_mismatches025": [],
              "reference025_ref": {"sha256": proof.EXPECTED_REFERENCE025_REPORT_SHA256},
              "no_fit_set_delta": {"new_026": [], "lost_026": []},
              "error_donors": [], "no_fit_count": 32, "no_fit_donors": sorted(f"id{i}" for i in range(32)),
              "not_proven_no_fit_count": 51, "original_find_checks": 96, "rows": rows}
    monkeypatch.setattr(proof, "_pinned_json", lambda path, digest: (binding, 100)
                        if path.name == "binding.json" else (report, 100))
    monkeypatch.setattr(proof, "EXPECTED_CATALOG_CANONICAL_SHA256", proof.canonical_sha(catalog))
    monkeypatch.setattr(proof, "file_ref", lambda path: {"sha256":
                        proof.EXPECTED_CURRENT_PLACEMENT_SHA256 if path.name == "placement.py"
                        else proof.EXPECTED_ADAPTER_SHA256 if path.name == "d_fine_cache024.py"
                        else proof.EXPECTED_CATALOG_CODE_SHA256})
    return Bundle(), catalog, {"placement": {**reference, "coarse_cfg_fallback023": True}}, binding, report


def test_full_proof_only_excludes_exhaustively_rejected_d(monkeypatch):
    bundle, catalog, config, _, _ = _fixture(monkeypatch)
    indexed = proof._validate_and_index(bundle, catalog, config)
    assert set(indexed) == {f"Frozen/k{i}" for i in range(32)}
    proof._MEMO.clear(); proof._VERIFIED_SOURCES.clear()
    checked = []
    monkeypatch.setattr(proof, "resolve_ref", lambda root, ref: checked.append(ref) or root)
    assert proof.precheck_selected_d(bundle, catalog, {"D": "Frozen/k82"}, config) is False
    assert checked == []
    with pytest.raises(PlacementError) as ex:
        proof.precheck_selected_d(bundle, catalog, {"D": "Frozen/k0"}, config)
    assert retryable_geometry(ex.value)
    assert len(checked) == 7
    with pytest.raises(PlacementError):
        proof.precheck_selected_d(bundle, catalog, {"D": "Frozen/k0"}, config)
    assert len(checked) == 7  # one raw source verification per worker/donor


@pytest.mark.parametrize("change", ["report_fail", "report_mismatch", "nofit_delta", "row_seed",
                                    "catalog", "policy", "manifest", "source_ref", "adapter", "reference", "reference025", "reference025_status"])
def test_proof_or_authority_tamper_fails_closed(monkeypatch, change):
    bundle, catalog, config, binding, report = _fixture(monkeypatch)
    if change == "report_fail": report["status"] = "FAIL"
    elif change == "report_mismatch": report["status_mismatches"].append({"key": "Frozen/k0"})
    elif change == "nofit_delta": report["no_fit_set_delta"]["new_026"].append("id0")
    elif change == "row_seed": report["rows"][0]["original_find_multiple_seed_checks"][2]["result"] = "UNKNOWN"
    elif change == "catalog": catalog["rows"][0]["included_factors"] = ["C", "D"]
    elif change == "policy": config["placement"]["max_attempts"] = 64
    elif change == "manifest": bundle.manifest_ref["sha256"] = "b" * 64
    elif change == "source_ref": bundle.rows["Frozen/k0"]["original_ref"] = {"path": "changed", "sha256": "b"*64, "bytes": 2}
    elif change == "adapter":
        old_file_ref = proof.file_ref
        monkeypatch.setattr(proof, "file_ref", lambda path: {"sha256": "b" * 64}
                            if path.name == "d_fine_cache024.py" else old_file_ref(path))
    elif change == "reference": binding["refs"]["reference_report023"]["sha256"] = "b" * 64
    elif change == "reference025": binding["refs"]["reference_report025"]["sha256"] = "b" * 64
    elif change == "reference025_status": report["status_mismatches025"].append({"key": "Frozen/k0"})
    with pytest.raises(proof.DNoFitProofError):
        proof._validate_and_index(bundle, catalog, config)


def test_pinned_json_missing_or_tampered(tmp_path, monkeypatch):
    p = tmp_path / "report.json"
    with pytest.raises(proof.DNoFitProofError): proof._pinned_json(p, "a" * 64)
    p.write_text("{}")
    with pytest.raises(proof.DNoFitProofError): proof._pinned_json(p, "b" * 64)


def test_engine_uses_existing_retry_path_before_donor_decode(monkeypatch):
    class Bundle:
        groups = {"Background": ["Background/bg"]}
        rows = {"Background/bg": {"id": "bg"}, **{
            f"Frozen/{f}": {"id": f} for f in "DFG"}}
        asset_calls = 0
        def load(self, key):
            assert key == "Background/bg"
            return np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), bool), {}
        def asset(self, key, factor):
            self.asset_calls += 1
            raise AssertionError("D proof exclusion must precede every donor asset decode")

    bundle = Bundle()
    catalog = {"eligible": {f: [f"Frozen/{f}"] for f in "DFG"},
               "rows": [{"key": f"Frozen/{f}", "factor": f,
                         "included_factors": [f], "patch_native_pixels": 1}
                        for f in "DFG"]}
    config = {"seed": 1, "positive_count": 2, "C_fraction": 0,
              "max_donor_combinations_per_sample": 1, "placement": {}}
    monkeypatch.setattr(engine, "D_NO_FIT_PROOF026_ENABLED", True)
    monkeypatch.setattr(engine, "prepare_surface", lambda *a, **k:
                        (np.zeros((2, 2, 3), np.uint8), None,
                         {"_valid_surface": np.ones((2, 2), bool)}))
    monkeypatch.setattr(engine, "circle_mask", lambda size: np.ones((2, 2), bool))
    seen = []
    def nofit(_bundle, _catalog, picked, _config):
        seen.append(dict(picked))
        raise PlacementError("D donor D cannot fit without clipping or overlap; proof table026")
    monkeypatch.setattr(engine, "precheck_selected_d", nofit)
    with pytest.raises(engine.GeometryExhausted, match="No compliant donor placement"):
        engine.generate_positive(bundle, catalog, 0, config)
    assert seen == [{"D": "Frozen/D", "F": "Frozen/F", "G": "Frozen/G"}]
    assert bundle.asset_calls == 0


def test_engine_fails_closed_on_proof_mismatch_before_decode(monkeypatch):
    # Reuse the same generation setup while substituting a nonretryable proof
    # error. A failed authority check must never become an ordinary no-fit row.
    class Bundle:
        groups = {"Background": ["Background/bg"]}
        rows = {"Background/bg": {"id": "bg"}, **{
            f"Frozen/{f}": {"id": f} for f in "DFG"}}
        def load(self, key): return np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), bool), {}
        def asset(self, key, factor): raise AssertionError("No asset decode on invalid proof")
    catalog = {"eligible": {f: [f"Frozen/{f}"] for f in "DFG"},
               "rows": [{"key": f"Frozen/{f}", "factor": f,
                         "included_factors": [f], "patch_native_pixels": 1}
                        for f in "DFG"]}
    config = {"seed": 1, "positive_count": 2, "C_fraction": 0,
              "max_donor_combinations_per_sample": 1, "placement": {}}
    monkeypatch.setattr(engine, "D_NO_FIT_PROOF026_ENABLED", True)
    monkeypatch.setattr(engine, "prepare_surface", lambda *a, **k:
                        (np.zeros((2, 2, 3), np.uint8), None,
                         {"_valid_surface": np.ones((2, 2), bool)}))
    monkeypatch.setattr(engine, "circle_mask", lambda size: np.ones((2, 2), bool))
    monkeypatch.setattr(engine, "precheck_selected_d", lambda *a, **k:
                        (_ for _ in ()).throw(proof.DNoFitProofError("changed authority")))
    with pytest.raises(proof.DNoFitProofError, match="changed authority"):
        engine.generate_positive(Bundle(), catalog, 0, config)


def test_026_packed_proof_and_geometry_source_pins():
    package = Path(__file__).resolve().parents[3] / "Synthesis" / "vendor014" / "eafd_synthesis"
    report, _ = proof._pinned_json(package / "proof_D_no_fit026" / "report.json",
                                   proof.EXPECTED_REPORT_SHA256)
    binding, _ = proof._pinned_json(package / "proof_D_no_fit026" / "binding.json",
                                    proof.EXPECTED_BINDING_SHA256)
    assert report["status"] == "PASS_BOUNDED_D_FEASIBILITY_026"
    assert report["checked_donors"] == 83 and report["no_fit_count"] == 32
    assert report["status_mismatches"] == []
    assert report["no_fit_set_delta"] == {"new_026": [], "lost_026": []}
    assert binding["refs"]["reference_report023"]["sha256"] == proof.EXPECTED_REFERENCE023_REPORT_SHA256
    assert proof.file_ref(package / "placement.py")["sha256"] == proof.EXPECTED_CURRENT_PLACEMENT_SHA256
    assert proof.file_ref(package.parents[1] / "d_fine_cache024.py")["sha256"] == proof.EXPECTED_ADAPTER_SHA256
