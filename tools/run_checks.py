"""Run release checks in isolated processes so legacy flat imports cannot collide."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    commands = [
        ([sys.executable, "tools/verify_release.py"], None),
        ([sys.executable, "-m", "pytest", "tools/tests/synthesis", "-q"], "Synthesis"),
        ([sys.executable, "-m", "pytest", "tools/cache/tests", "-q"], "tools/cache"),
        ([sys.executable, "-m", "pytest", "tools/tests/runtime", "-q"], None),
        ([sys.executable, "Model/inference/package/infer_current_001.py", "--self-check"], None),
    ]
    for command, pythonpath in commands:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if pythonpath:
            env["PYTHONPATH"] = str(ROOT / pythonpath)
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
