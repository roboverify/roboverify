"""Settings shared by all suites, read from environment variables."""
import os
from pathlib import Path


def grasp_service_dir():
    """Directory prepared by `roboverify-grasp-install` (Contact-GraspNet, ORA adapter, Python environment)."""
    value = os.environ.get("ROBOVERIFY_GRASP_DIR")
    if not value:
        raise RuntimeError("ROBOVERIFY_GRASP_DIR is not set")
    return Path(value).expanduser()


def deepseek_api_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    return key
