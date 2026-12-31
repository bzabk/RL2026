import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "cluster" / "sync_results.sh"


def run_sync(tmp_path, *options, missing=False):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    capture = tmp_path / "rsync-arguments.txt"

    remote_paths = (
        "-\\n-\\n"
        if missing
        else "/remote/outputs\\n/remote/logs\\n"
    )

    ssh = bin_dir / "ssh"
    ssh.write_text(
        "#!/usr/bin/env bash\n"
        "cat >/dev/null\n"
        f"printf '%b' '{remote_paths}'\n"
    )
    ssh.chmod(0o755)

    rsync = bin_dir / "rsync"
    rsync.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$@" >> "$RSYNC_CAPTURE"\n'
    )
    rsync.chmod(0o755)

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RSYNC_CAPTURE": str(capture),
    }

    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--results-dir",
            str(tmp_path / "results"),
            "--logs-dir",
            str(tmp_path / "logs"),
            *options,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr

    arguments = (
        capture.read_text()
        if capture.exists()
        else ""
    )

    return arguments


def test_default_sync_excludes_checkpoints(tmp_path):
    arguments = run_sync(tmp_path)

    assert "--exclude=*.pkl" in arguments
    assert "--exclude=*.pt" in arguments
    assert "--exclude=*.tmp" in arguments
    assert "--exclude=.run.lock" in arguments

    assert "/remote/outputs/" in arguments
    assert "/remote/logs/" in arguments


def test_full_sync_includes_checkpoints(tmp_path):
    arguments = run_sync(
        tmp_path,
        "--all",
        "--no-logs",
    )

    assert "--exclude=*.pkl" not in arguments
    assert "--exclude=*.pt" not in arguments
    assert "--exclude=*.tmp" in arguments

    assert "/remote/outputs/" in arguments
    assert "/remote/logs/" not in arguments


def test_dry_run_does_not_transfer_files(tmp_path):
    arguments = run_sync(
        tmp_path,
        "--dry-run",
    )

    assert arguments == ""
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "logs").exists()


def test_missing_remote_directories(tmp_path):
    arguments = run_sync(
        tmp_path,
        missing=True,
    )

    assert arguments == ""