import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_copied_sources_and_documents_are_exact():
    assert load("verify_release").verify() >= 50


def test_relocation_never_accepts_a_different_checkpoint(tmp_path):
    candidate = tmp_path / "different.pt"
    candidate.write_bytes(b"not the approved epoch28 checkpoint")
    with pytest.raises(ValueError, match="hash or size differs"):
        load("prepare_inference").prepare(candidate, tmp_path / "output")


def test_reference_check_uses_content_and_size(tmp_path):
    candidate = tmp_path / "asset"
    candidate.write_bytes(b"original")
    ref = {"sha256": hashlib.sha256(b"original").hexdigest(), "bytes": 8}
    tool = load("prepare_inference")
    assert tool.bound_ref(candidate, ref)["sha256"] == ref["sha256"]
    candidate.write_bytes(b"modified")
    with pytest.raises(ValueError):
        tool.bound_ref(candidate, ref)


def test_training_preparation_keeps_native_geometry_and_fixed_split(tmp_path):
    import json
    tool = load("prepare_training")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "cache_completed.json").write_text(json.dumps({
        "schema": "eafd.cnn034_native_cache22k.v1", "status": "CACHE22K_COMPLETE",
        "counts": {"positive": 20000, "negative": 2000}, "total_rows": 22000,
    }))
    spec = tool.prepare(cache, tmp_path / "new_run")
    assert spec["input_geometry"]["scale"] == 1.0
    assert spec["input_geometry"]["shape_hw"] == [2048, 2048]
    assert spec["initialization"] == "fresh_random"
    assert spec["cache_root"] == str(cache)
    split = json.loads(Path(spec["split_ref"]["path"]).read_bytes())
    train, validation = set(split["train_ids"]), set(split["validation_ids"])
    assert len(train) == 19800 and len(validation) == 2200 and not train & validation
    assert sum(s.startswith("positive_") for s in validation) == 2000
    assert sum(s.startswith("negative_") for s in validation) == 200
    saved = tmp_path / "spec.json"
    saved.write_text(json.dumps(spec))
    import sys
    sys.path.insert(0, str(ROOT / "Model/training"))
    from run_training_22000 import load_bound_spec
    load_bound_spec(saved)  # Contract validation only; no model or optimizer created.


def test_training_preparation_rejects_partial_cache(tmp_path):
    import json
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "cache_completed.json").write_text(json.dumps({"status": "CACHE22K_PILOT_COMPLETE"}))
    with pytest.raises(ValueError, match="Complete native22k cache required"):
        load("prepare_training").prepare(cache, tmp_path / "new_run")
