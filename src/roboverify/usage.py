"""Provider-reported token usage per call, grouped by role (generation / verification)."""
import threading
import time
from pathlib import Path

from .files import write_json

FIELDS = ["input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens", "total_tokens"]


def normalize(raw):
    """Map DeepSeek / OpenAI-style usage objects to common field names."""
    raw = raw or {}
    details = raw.get("completion_tokens_details") or raw.get("output_tokens_details") or {}
    prompt_details = raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    return dict(
        input_tokens=raw.get("prompt_tokens", raw.get("input_tokens")),
        cached_input_tokens=raw.get("prompt_cache_hit_tokens", prompt_details.get("cached_tokens")),
        cache_miss_tokens=raw.get("prompt_cache_miss_tokens"),
        output_tokens=raw.get("completion_tokens", raw.get("output_tokens")),
        reasoning_output_tokens=details.get("reasoning_tokens"),
        total_tokens=raw.get("total_tokens"),
    )


class Ledger:
    """Thread-safe usage ledger written to ``usage-ledger.json`` and ``usage-summary.json``."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rows = []
        self.lock = threading.RLock()

    def add(self, role, context, usage, wall_seconds, model=None):
        with self.lock:
            self.rows.append(
                dict(
                    role=role,
                    context=context,
                    usage=normalize(usage),
                    raw_usage=usage,
                    model=model,
                    wall_seconds=wall_seconds,
                    status="returned",
                )
            )
            self.save()

    def unknown(self, role, context, reason):
        with self.lock:
            self.rows.append(dict(role=role, context=context, status="unknown", usage=None, reason=reason))
            self.save()

    def summary(self):
        groups = {}
        for role in sorted({r["role"] for r in self.rows}):
            rows = [r for r in self.rows if r["role"] == role]
            known = {
                k: sum(r["usage"][k] for r in rows if r.get("usage") and r["usage"].get(k) is not None) for k in FIELDS
            }
            missing = {k: sum(not r.get("usage") or r["usage"].get(k) is None for r in rows) for k in FIELDS}
            groups[role] = dict(
                calls=len(rows),
                recorded_usage=known,
                missing_usage_fields=missing,
                unknown_calls=sum(r["status"] == "unknown" for r in rows),
            )
        return dict(
            roles=groups,
            updated_at=time.time(),
            note="Cached input and reasoning output are subsets of input and output tokens.",
        )

    def save(self):
        with self.lock:
            write_json(self.root / "usage-ledger.json", self.rows)
            write_json(self.root / "usage-summary.json", self.summary())

