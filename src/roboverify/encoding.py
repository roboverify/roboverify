"""Lossless compact JSON encoding of model inputs.

Repeated long values are stored once and referenced; nothing is rounded, dropped or summarised.
"""
import base64
import collections
import hashlib
import json
from pathlib import Path

TAG = "$shared_ref"
FORMAT = "lossless-context"
MIN_SHARED_CHARS = 160


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def pack(value):
    """Return the shared-reference encoding of ``value`` if it is shorter, else ``value`` itself."""
    counts = collections.Counter()

    def count(x):
        if isinstance(x, dict):
            if TAG in x:
                raise ValueError("Reserved reference key in original input")
            for v in x.values():
                count(v)
        elif isinstance(x, list):
            for v in x:
                count(v)
        if isinstance(x, (dict, list, str)):
            key = compact(x)
            if len(key) >= MIN_SHARED_CHARS:
                counts[key] += 1

    count(value)
    definitions = []
    indices = {}

    def encode(x):
        key = compact(x) if isinstance(x, (dict, list, str)) else None
        shared = key is not None and counts[key] > 1
        if shared and key in indices:
            return {TAG: indices[key]}
        if isinstance(x, dict):
            encoded = {k: encode(v) for k, v in x.items()}
        elif isinstance(x, list):
            encoded = [encode(v) for v in x]
        else:
            encoded = x
        if not shared:
            return encoded
        index = len(definitions)
        definitions.append(encoded)
        indices[key] = index
        return {TAG: index}

    root = encode(value)
    packed = {
        "format": FORMAT,
        "reading_instructions": "Every object containing only " + TAG + " refers to the zero-based entry of "
        "shared_values. Substitute that value exactly, recursively. References preserve every original "
        "occurrence, field, measurement, precision and order; no observations or images are removed.",
        "shared_values": definitions,
        "value": root,
    }
    assert unpack(packed) == value
    return packed if len(compact(packed)) < len(compact(value)) else value


def unpack(value):
    if not isinstance(value, dict) or value.get("format") != FORMAT:
        return value
    definitions = value["shared_values"]

    def restore(x, active=()):
        if isinstance(x, dict) and set(x) == {TAG}:
            i = x[TAG]
            assert type(i) is int and 0 <= i < len(definitions) and i not in active
            return restore(definitions[i], active + (i,))
        if isinstance(x, dict):
            return {k: restore(v, active) for k, v in x.items()}
        if isinstance(x, list):
            return [restore(v, active) for v in x]
        return x

    return restore(value["value"])


def content(inputs):
    """Turn inputs ({'type': 'text'|'localImage'}) into chat content blocks.

    A text block of the form ``header\\n<json>`` has its JSON packed; images are inlined as PNG data URLs.
    """
    result = []
    for x in inputs:
        if x["type"] == "text":
            text = x["text"]
            if "\n" in text:
                prefix, tail = text.split("\n", 1)
                try:
                    value = json.loads(tail)
                    encoded = pack(value)
                    assert unpack(encoded) == value
                    text = prefix + "\n" + compact(encoded)
                except json.JSONDecodeError:
                    pass
            result.append({"type": "text", "text": text})
        elif x["type"] == "localImage":
            path = Path(x["path"])
            assert path.suffix.lower() == ".png"
            data = base64.b64encode(path.read_bytes()).decode()
            result.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
        else:
            raise ValueError("Unsupported public input type")
    return result


def slim(value):
    """Replace inline images by their sha256 so request logs stay small."""
    if isinstance(value, str) and value.startswith("data:image/") and ";base64," in value:
        raw = base64.b64decode(value.split(",", 1)[1], validate=True)
        return "image-sha256:" + hashlib.sha256(raw).hexdigest() + ";bytes:" + str(len(raw))
    if isinstance(value, dict):
        return {k: slim(v) for k, v in value.items()}
    if isinstance(value, list):
        return [slim(v) for v in value]
    return value
