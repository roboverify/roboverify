"""External resources, read from environment variables (see examples/robocasa/config.example.env)."""
import os
from pathlib import Path


def _path(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set (see examples/robocasa/config.example.env)")
    return Path(value).expanduser()


def benchmark_dir():
    """RoboCasa-180 benchmark package: contains cases.json, benchmark.py (Recovery) and judge.py."""
    return _path("ROBOCASA180_DIR")
