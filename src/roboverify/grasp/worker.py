"""Contact-GraspNet worker for the propose_grasps tool.

Loads ORA's GraspService once, then answers requests placed in ``<mailbox>/requests/<id>/request.json`` by writing
``response.json`` next to them. Prepare ``--service-dir`` with roboverify-grasp-install.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-dir", type=Path, required=True)
    parser.add_argument("--mailbox", type=Path, required=True)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.18, help="share the simulator's GPU")
    args = parser.parse_args()

    source = args.service_dir / "contact_graspnet_pytorch"
    adapter = args.service_dir / "ora" / "resident.py"
    spec = importlib.util.spec_from_file_location("ora_grasp_resident", adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import torch

    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device=0)
    checkpoints = source / "checkpoints" / "contact_graspnet"
    service = module.GraspService(
        source_root=source, checkpoint=checkpoints / "checkpoints" / "model.pt", config=checkpoints / "config.yaml"
    )
    inbox = args.mailbox / "requests"
    inbox.mkdir(parents=True, exist_ok=True)
    write(args.mailbox / "worker-health.json", service.health())
    while not (args.mailbox / "stop-worker").exists():
        for request in sorted(inbox.glob("*/request.json")):
            result = request.with_name("response.json")
            claim = request.with_name("claimed.json")
            if result.exists() or claim.exists():
                continue
            data = request.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            with claim.open("x") as stream:
                json.dump(dict(pid=os.getpid(), request_sha256=digest), stream)
            started = time.monotonic()
            try:
                payload = json.loads(data)
                assert type(payload["max_candidates"]) is int and 1 <= payload["max_candidates"] <= 5
                response = service.infer(payload)
                response["metrics"] = dict(elapsed_seconds=time.monotonic() - started)
                response["request_sha256"] = digest
                write(result, response)
            except Exception as error:
                write(result, dict(status="failed", error=f"{type(error).__name__}: {error}", request_sha256=digest))
                traceback.print_exc()
        time.sleep(0.5)


if __name__ == "__main__":
    main()
