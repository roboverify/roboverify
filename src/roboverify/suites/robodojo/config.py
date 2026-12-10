"""External resources, read from environment variables (see examples/robodojo/config.example.env)."""
import os
from pathlib import Path


def _path(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set (see examples/robodojo/config.example.env)")
    return Path(value).expanduser()


def benchmark_dir():
    """RoboDojo-220 benchmark package: contains cases.json, the recorded source episodes and judge.py."""
    return _path("ROBODOJO220_DIR")


def cases_file():
    """JSON list of cases (see docs/robodojo/SETUP.md); relative source paths resolve against its directory."""
    return benchmark_dir() / "cases.json"


def robodojo_root():
    """RoboDojo source checkout; the simulator server runs with it as working directory and on PYTHONPATH."""
    return _path("ROBODOJO_ROOT")


def robodojo_python():
    """Python interpreter of the RoboDojo / Isaac Lab environment."""
    return _path("ROBODOJO_PYTHON")


def kit_args():
    """Optional extra Isaac Sim Kit arguments for the simulator server."""
    return os.environ.get("ROBODOJO_KIT_ARGS", "")
