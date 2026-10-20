"""Locate the frozen comparison fixtures without an external old checkout."""
import os
from pathlib import Path

for version in ("019", "020", "021", "025"):
    os.environ.setdefault(
        f"EAFD_REFERENCE{version}_ROOT",
        str(Path(__file__).parent / "reference" / version),
    )
