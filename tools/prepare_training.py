"""Prepare a fresh native2048 10-epoch spec; no training or cache writes."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def reference(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def prepare(cache, output):
    cache, output = Path(cache).expanduser().resolve(), Path(output).expanduser().resolve()
    if output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output)
                              for p in (cache, ROOT / "Model", ROOT / "configs")):
        raise ValueError("A fresh output separate from cache and code is required")
    spec = json.loads((ROOT / "configs/reference/training_spec.original.json").read_bytes())
    completion = cache / "cache_completed.json"
    record = json.loads(completion.read_bytes())
    if not (record.get("schema") == "eafd.cnn034_native_cache22k.v1"
            and record.get("status") == "CACHE22K_COMPLETE"
            and record.get("counts") == {"positive": 20000, "negative": 2000}
            and record.get("total_rows") == 22000):
        raise ValueError("Complete native22k cache required")
    spec["cache_root"] = str(cache)
    spec["cache_completion_ref"] = reference(completion)
    spec["output_root"] = str(output)
    spec["package_root"] = str(ROOT / "Model/training")
    split = reference(ROOT / "configs/split_22000.json")
    if any(split[k] != spec["split_ref"][k] for k in ("sha256", "bytes")):
        raise ValueError("Original stratified 90/10 split changed")
    spec["split_ref"] = split
    for name, old in spec["code_refs"].items():
        current = reference(ROOT / "Model/training" / name)
        if any(current[k] != old[k] for k in ("sha256", "bytes")):
            raise ValueError("Training source differs: " + name)
    spec.pop("baseline_spec_ref", None)  # Historical provenance, never a runtime input.
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = prepare(args.cache, args.output)
    args.spec.parent.mkdir(parents=True, exist_ok=True)
    with args.spec.open("x", encoding="utf-8") as stream:
        json.dump(spec, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(args.spec.resolve())


if __name__ == "__main__":
    main()
