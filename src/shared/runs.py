"""A record of what ran and where, saved next to every run's results."""
import datetime as dt
import importlib.metadata
import platform
import shutil
import subprocess
from pathlib import Path

from .config import ROOT


def _command(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=60).stdout.strip()
    except Exception as e:  # e.g. git or nvidia-smi not found
        return f"(not available: {type(e).__name__})"


def write_environment(out: Path, config_path: str) -> None:
    """What ran, and where: the code version, the config, the GPU and driver, every installed library version."""
    import torch

    lines = [f"written: {dt.datetime.now():%Y-%m-%d %H:%M}", f"code version (git commit): {_command('git', 'rev-parse', 'HEAD')}",
             f"uncommitted changes: {_command('git', 'status', '--short') or 'none'}", f"computer: {platform.platform()}",
             f"python: {platform.python_version()}", f"torch: {torch.__version__} (CUDA {torch.version.cuda})",
             f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", "",
             "nvidia-smi:", _command("nvidia-smi"), "", "installed libraries:"]
    lines += sorted(f"  {d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    (out / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copy(ROOT / config_path if not Path(config_path).is_absolute() else config_path, out / "config.yaml")

