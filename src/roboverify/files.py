"""JSON file helpers."""
import json
import os
import uuid
from pathlib import Path


def plain(value):
    """Convert numpy values to JSON-compatible Python values."""
    return json.loads(
        json.dumps(value, default=lambda v: v.tolist() if hasattr(v, "tolist") else v.item(), allow_nan=False)
    )


def write_json(path, value):
    """Atomically write ``value`` as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(
            value, f, ensure_ascii=False, indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)
        )
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def append_jsonl(path, row):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(row, default=lambda x: x.tolist() if hasattr(x, "tolist") else x.item(), allow_nan=False) + "\n"
        )
