"""External resources, read from environment variables (see examples/polaris/config.example.env)."""
import importlib.util
import os
from pathlib import Path


def _path(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set (see examples/polaris/config.example.env)")
    return Path(value).expanduser()


def benchmark_dir():
    """PolaRiS-120 benchmark package: cases.json, judge.py, runtime/ (restore_reference.py) and episodes/."""
    return _path("POLARIS120_DIR")


def kit_experience():
    """Isaac Sim Kit experience file; defaults to isaacsim.exp.base.python.kit of the installed isaacsim package."""
    value = os.environ.get("POLARIS_KIT_EXPERIENCE")
    if value:
        return str(Path(value).expanduser())
    spec = importlib.util.find_spec("isaacsim")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("isaacsim is not installed; set POLARIS_KIT_EXPERIENCE")
    return str(Path(list(spec.submodule_search_locations)[0]) / "apps" / "isaacsim.exp.base.python.kit")


def kit_cache_dir():
    """Kit token and derived-data caches go under $XDG_CACHE_HOME."""
    return str(_path("XDG_CACHE_HOME"))
