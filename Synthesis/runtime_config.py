"""Validate current execution options without historical cross-run migration."""
from pathlib import Path
import re


def reject_legacy_import(root, config):
    root = Path(root)
    if ("import_completed020" in config or (root / "import_completed020.json").exists()
            or (root / "source_imports").exists()):
        raise ValueError("Historical cross-run imports are unsupported; use a fresh output or resume its own run")


def validate_runtime_config(config):
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    if "import_completed020" in config:
        raise ValueError("Historical cross-run imports are unsupported")
    performance = config.get("performance020", {})
    if (not isinstance(performance, dict) or set(performance) - {"exact_cuda"}
            or "exact_cuda" in performance and type(performance["exact_cuda"]) is not bool):
        raise ValueError("Unknown or invalid CUDA execution control")
    cache = config.get("catalog_cache")
    if cache is not None and not isinstance(cache, dict):
        raise ValueError("Catalog-cache control must be an object")
    fine = config.get("D_fine_cache024")
    if fine is not None:
        if (not isinstance(fine, dict) or set(fine) != {"manifest", "fallback_on_cache_miss"}
                or fine["fallback_on_cache_miss"] is not True):
            raise ValueError("D fine cache must retain the original-search fallback")
        ref = fine["manifest"]
        if (not isinstance(ref, dict) or set(ref) != {"path", "sha256", "bytes"}
                or not isinstance(ref["path"], str) or not Path(ref["path"]).is_absolute()
                or not isinstance(ref["sha256"], str) or re.fullmatch("[0-9a-f]{64}", ref["sha256"]) is None
                or type(ref["bytes"]) is not int or ref["bytes"] <= 0):
            raise ValueError("D fine cache requires a pinned absolute manifest")
    placement = config.get("placement", {})
    if (isinstance(placement, dict) and "coarse_cfg_fallback023" in placement
            and type(placement["coarse_cfg_fallback023"]) is not bool):
        raise ValueError("Coarse CFG search control must be a JSON boolean")
