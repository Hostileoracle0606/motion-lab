"""Source, environment and hardware provenance recorded with every artifact."""

import platform
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance() -> dict:
    import mujoco
    import numpy
    import torch

    status = _git("status", "--porcelain", "--untracked-files=no")
    chip = None
    if sys.platform == "darwin":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            chip = None
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty_tracked": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "chip": chip,
        "logical_cpus": __import__("os").cpu_count(),
        "numpy": numpy.__version__, "torch": torch.__version__, "mujoco": mujoco.__version__,
        "argv": sys.argv,
    }
