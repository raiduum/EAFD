"""Relocate the approved inference spec; never run a model or alter its assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bound_ref(path, expected):
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Regular file required: {path}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    actual = {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}
    if any(actual[key] != expected[key] for key in ("sha256", "bytes")):
        raise ValueError(f"Approved asset hash or size differs: {path}")
    return actual


def prepare(checkpoint, output, *, batch_size=8, cpu_workers=4, main_threads=16):
    spec = json.loads((ROOT / "configs/reference/inference_spec.original.json").read_bytes())
    spec["checkpoint_ref"] = bound_ref(checkpoint, spec["checkpoint_ref"])
    binding_path = ROOT / "Model/inference/reference/training_binding.json"
    spec["binding_ref"] = bound_ref(binding_path, spec["binding_ref"])
    package = ROOT / "Model/inference/package"
    for name, ref in spec["code_refs"].items():
        spec["code_refs"][name] = bound_ref(package / name, ref)
    spec["policy_ref"] = bound_ref(
        ROOT / "Model/inference/policy/runtime_policy001.json", spec["policy_ref"]
    )
    shared = ROOT / "Model/training"
    binding = json.loads(binding_path.read_bytes())
    for name in ("task_cnn_033.py", "train_engine_030.py"):
        bound_ref(shared / name, binding["code_refs"][name])
    spec["shared_package_root"] = str(shared)
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise ValueError("Output must be a new directory")
    protected = [ROOT / "Model", ROOT / "configs", Path(checkpoint).expanduser().resolve().parent]
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("Output must be separate from code, policy, and checkpoint")
    for name, value, lo, hi in (("batch_size", batch_size, 1, 14),
            ("cpu_workers", cpu_workers, 1, 8), ("main_threads", main_threads, 1, 32)):
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"Invalid resource setting: {name}")
        spec[name] = value
    spec["output_root"] = str(output)
    spec["shard_count"] = 1
    spec.pop("manifest_ref", None)  # Supply --image or --manifest to the runner.
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh inference output directory")
    parser.add_argument("--spec", type=Path, required=True, help="New JSON file to write")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--main-threads", type=int, default=16)
    args = parser.parse_args()
    spec = prepare(args.checkpoint, args.output, batch_size=args.batch_size,
                   cpu_workers=args.cpu_workers, main_threads=args.main_threads)
    args.spec.parent.mkdir(parents=True, exist_ok=True)
    with args.spec.open("x", encoding="utf-8") as stream:
        json.dump(spec, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(args.spec.resolve())


if __name__ == "__main__":
    main()
