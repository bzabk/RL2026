from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]

SCRIPT = ROOT / "scripts" / "run_experiment.py"

CONFIG = (
    ROOT
    / "configs"
    / "experiments"
    / "checkpoint_quick.yaml"
)


@pytest.mark.parametrize(
    "mode",
    [
        "--dry-run",
        "--count",
        "--print-output-dir",
        "--snapshot",
        "--gpu-capable",
    ],
)
def test_planning_does_not_import_numerical_libraries(mode, tmp_path):
    code = """
import importlib.abc
import runpy
import sys


class BlockNumericalLibraries(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"numpy", "torch"}:
            raise ImportError(f"{fullname} is unavailable")


sys.meta_path.insert(0, BlockNumericalLibraries())

sys.argv = sys.argv[1:]

runpy.run_path(
    sys.argv[0],
    run_name="__main__",
)
"""

    args = [
        sys.executable,
        "-c",
        code,
        str(SCRIPT),
        str(CONFIG),
        mode,
    ]

    if mode == "--snapshot":
        args.append(str(tmp_path / "snapshot.yaml"))

    result = subprocess.run(
        args,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr