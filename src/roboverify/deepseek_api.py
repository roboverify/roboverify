"""DeepSeek Chat Completions with exact-byte image uploads.

Inline PNG images are uploaded once to the Files API (cached by sha256) and replaced by file references, so large
multi-image requests stay within the request size limit. Text, tools and message order are unchanged.
"""
import base64
import copy
import hashlib
import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from . import config
from .encoding import compact, slim
from .files import write_json

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"
REQUEST_TIMEOUT_S = 1800
UPLOAD_TIMEOUT_S = 600
FILE_TTL_S = 2592000

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_STATUS_RETRIES = 6
MAX_NETWORK_RETRIES = 2

_upload_locks = {}
_upload_guard = threading.Lock()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _with_retries(send, folder, label):
    """Retry HTTP 429/5xx with backoff and network errors at most twice; every failure is recorded."""
    status_retries = network_retries = attempt = 0
    while True:
        try:
            return send()
        except BaseException as error:
            if isinstance(error, urllib.error.HTTPError):
                kind = "status" if error.code in RETRY_STATUS else "final"
            elif isinstance(
                error, (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, http.client.HTTPException)
            ):
                kind = "network"
            else:
                kind = "final"
            details = dict(at=time.time(), label=label, attempt=attempt, error_type=type(error).__name__, kind=kind)
            if isinstance(error, urllib.error.HTTPError):
                details["status"] = error.code
                try:
                    details["body"] = error.read()[:4000].decode("utf-8", "replace")
                except Exception:
                    pass
            write_json(Path(folder) / f"dispatch-error-{attempt:02d}.json", details)
            if kind == "status" and status_retries < MAX_STATUS_RETRIES:
                status_retries += 1
            elif kind == "network" and network_retries < MAX_NETWORK_RETRIES:
                network_retries += 1
            else:
                raise
            attempt += 1
            time.sleep(min(600, 30 * 2 ** min(status_retries + network_retries, 5)))


def upload_image(data, mime, cache_dir, key):
    """Upload one image to the Files API and return its file id; uploads are cached by content hash."""
    digest = _sha(data)
    with _upload_guard:
        lock = _upload_locks.setdefault(digest, threading.Lock())
    with lock:
        folder = Path(cache_dir) / digest
        folder.mkdir(parents=True, exist_ok=True)
        cached = folder / "response.json"
        if cached.exists():
            value = json.loads(cached.read_text())
            if value["bytes"] == len(data) and value.get("expires_at", time.time() + 1) > time.time() + 60:
                return value["id"]
        extension = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}[mime]
        filename = "image-" + digest + "." + extension
        boundary = "boundary" + uuid.uuid4().hex
        fields = {
            "purpose": "user_data",
            "expires_after[anchor]": "created_at",
            "expires_after[seconds]": str(FILE_TTL_S),
        }
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            for name, value in fields.items()
        ]
        parts += [
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode(),
            data,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
        body = b"".join(parts)

        def send():
            request = urllib.request.Request(
                BASE_URL + "/files",
                data=body,
                headers={"Authorization": "Bearer " + key, "Content-Type": "multipart/form-data; boundary=" + boundary},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=UPLOAD_TIMEOUT_S) as response:
                return response.read()

        raw = _with_retries(send, folder, "file_upload")
        value = json.loads(raw)
        assert value["bytes"] == len(data) and value["filename"] == filename
        cached.write_bytes(raw)
        return value["id"]


def replace_images(body, resolve):
    """Replace inline image blocks by file references; everything else stays identical."""
    result = copy.deepcopy(body)
    refs = []
    for mi, message in enumerate(result["messages"]):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for ci, part in enumerate(content):
            if part.get("type") != "image_url":
                continue
            url = part["image_url"]["url"]
            assert url.startswith("data:image/") and ";base64," in url
            prefix, encoded = url.split(",", 1)
            data = base64.b64decode(encoded, validate=True)
            mime = prefix[5:].split(";")[0]
            file_id = resolve(data, mime)
            content[ci] = {"type": "file", "file_id": file_id}
            refs.append(dict(message_index=mi, content_index=ci, file_id=file_id, image_sha256=_sha(data)))
    return result, refs


def chat(body, folder, cache_dir):
    """POST one chat completion; the request (images by hash) and the raw response are saved under ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    key = config.deepseek_api_key()
    (folder / "request.json").write_text(compact(slim(body)), encoding="utf-8")
    wire_body, refs = replace_images(body, lambda data, mime: upload_image(data, mime, cache_dir, key))
    wire = compact(wire_body).encode()
    started = time.monotonic()

    def send():
        request = urllib.request.Request(
            BASE_URL + "/chat/completions",
            data=wire,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return response.read()

    payload = _with_retries(send, folder, "chat")
    (folder / "response.json").write_bytes(payload)
    write_json(
        folder / "transport.json", dict(wall_seconds=time.monotonic() - started, images=refs, request_bytes=len(wire))
    )
    result = json.loads(payload)
    assert result.get("choices"), "Provider response has no choices"
    return result, time.monotonic() - started
