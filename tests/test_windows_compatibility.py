"""The runner must import and lock runs without the Unix-only modules."""
from pathlib import Path
import subprocess
import sys

SCRIPT = """
import signal, subprocess, sys, types  # subprocess checks the platform on import
sys.modules["fcntl"] = None
sys.modules["resource"] = None
del signal.SIGUSR1

held = set()
def locking(fd, mode, size):
    import os
    key = os.fstat(fd).st_ino
    if mode == 1:
        if key in held:
            raise PermissionError("locked")
        held.add(key)
    else:
        held.remove(key)
sys.modules["msvcrt"] = types.SimpleNamespace(LK_NBLCK=1, LK_UNLCK=0, locking=locking)

from pathlib import Path
from paper_soccer.training.run_state import run_lock
from paper_soccer.training.runner import train
from paper_soccer.training.train_config import TrainConfig

out = Path(sys.argv[1])
cfg = TrainConfig(out_dir=str(out), max_env_steps=200, milestones=(200,), eval_games=2)
assert train(cfg) == "done"
with run_lock(out):
    try:
        with run_lock(out):
            raise AssertionError("second lock acquired")
    except SystemExit:
        pass
"""


def test_training_without_unix_modules(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path.insert(0, 'src')\n" + SCRIPT,
         str(tmp_path / "run")],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
