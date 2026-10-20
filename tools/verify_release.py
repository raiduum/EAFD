"""Check copied source bytes without importing a model or opening private data."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify():
    manifest = json.loads((ROOT / "docs/source_manifest.json").read_bytes())
    records = manifest["copied_files"] + manifest.get("adapted_sources", [])
    for row in records:
        path = (ROOT / row["path"]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError("Missing/out-of-scope source: " + row["path"])
        raw = path.read_bytes()
        if len(raw) != row["bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("Source differs: " + row["path"])
    return len(records)


if __name__ == "__main__":
    print(f"PASS: {verify()} source/document files match their recorded SHA-256")
