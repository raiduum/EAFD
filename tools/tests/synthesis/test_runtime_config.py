import json
from pathlib import Path

import pytest

from runtime_config import reject_legacy_import, validate_runtime_config
import run_production as driver


def test_current_production_config_has_no_legacy_migration():
    root = Path(__file__).resolve().parents[3]
    config = json.loads((root / "configs/synthesis_2048.json").read_bytes())
    validate_runtime_config(config)


def test_old_cross_run_configuration_is_explicitly_rejected(tmp_path):
    with pytest.raises(ValueError, match="Historical cross-run imports"):
        validate_runtime_config({"import_completed020": {"source_root": "/old"}})
    (tmp_path / "source_imports").mkdir()
    with pytest.raises(ValueError, match="Historical cross-run imports"):
        reject_legacy_import(tmp_path, {})
    with pytest.raises(ValueError, match="Historical cross-run imports"):
        driver.finalize_receipts(tmp_path, {}, [], 0, 0)


def test_same_run_resume_keeps_C_transition_and_attempt_number(tmp_path):
    sid = "positive_000017"
    folder = tmp_path / "rejections" / sid
    folder.mkdir(parents=True)
    (folder / "0001.json").write_text(json.dumps({
        "id": sid, "attempt": 1, "status": "REJECT_SCORE_POLICY", "C_policy": {"next_force_C": True},
    }))
    state = driver.next_job_state(tmp_path, sid, 1, 17, {"seed": 27})
    assert state["next_attempt"] == 2
    assert state["force_C_for_next_attempt"] is True


def test_unknown_cuda_control_is_rejected():
    with pytest.raises(ValueError, match="CUDA execution control"):
        validate_runtime_config({"performance020": {"change_quality": True}})
