"""propose_grasps: Contact-GraspNet proposals for an image region the model selects.

Requests go to the grasp worker (grasp/worker.py) through a request directory: the tool writes
requests/<sha256>/request.json and waits for response.json.
"""
import hashlib
import json
import time
import uuid
from pathlib import Path

from roboverify.files import write_json
from ..robot.polaris_robot import ARMS
from .grasp_geometry import compile_proposals, request_from_polygon
from .measure import CAMERAS, schema

TIMEOUT_S = 300

TOOL = schema(
    "propose_grasps",
    "Propose geometric grasps for an image region YOU select. Supply a tight pixel polygon of the visible target "
    "surface in the original image. Uses public depth and the ORA Contact-GraspNet tool; no semantic segmentation. "
    "Returns at most 5 candidate Panda gripper-site poses and bounded next segments. Learned scores do not establish "
    "collision freedom or a retained grasp. Choose a feasible approach, execute it, then observe the effect.",
    dict(
        camera=dict(type="string", enum=CAMERAS),
        arm=dict(type="string", enum=list(ARMS)),
        polygon=dict(
            type="array",
            minItems=3,
            maxItems=32,
            items=dict(type="array", minItems=2, maxItems=2, items=dict(type="integer")),
        ),
        max_candidates=dict(type="integer", minimum=1, maximum=5),
    ),
    ["camera", "arm", "polygon", "max_candidates"],
)


def _submit(mailbox, digest, request):
    """Hand ``request`` to the worker and wait for its response file."""
    health = mailbox / "worker-health.json"
    assert health.exists() and json.loads(health.read_text()).get("ready"), "Grasp worker is not ready"
    folder = mailbox / "requests" / digest
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "request.json").exists():
        upload = folder / ("upload-" + uuid.uuid4().hex + ".tmp")
        upload.write_bytes(request.read_bytes())
        upload.rename(folder / "request.json")
    deadline = time.monotonic() + TIMEOUT_S
    while not (folder / "response.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Grasp tool pending; retained request is not resubmitted")
        time.sleep(2)
    return folder / "response.json"


def execute(args, obs, depths, directory, mailbox):
    camera = args["camera"]
    assert camera in CAMERAS
    assert args["arm"] in ARMS
    root = Path(directory) / "grasp-tool"
    root.mkdir(exist_ok=True)
    payload, audit = request_from_polygon(
        depths[camera], obs["tool_calibration"][camera], args["polygon"], args["max_candidates"], seed=obs["tick"]
    )
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    folder = root / digest
    folder.mkdir(exist_ok=True)
    request = folder / "request.json"
    write_json(request, payload)
    write_json(folder / "input-audit.json", dict(camera=camera, tick=obs["tick"], arguments=args, **audit))
    if not (folder / "response.json").exists():
        (folder / "response.json").write_bytes(_submit(Path(mailbox), digest, request).read_bytes())
    response = json.loads((folder / "response.json").read_text())
    assert response["request_sha256"] == hashlib.sha256(request.read_bytes()).hexdigest()
    if response.get("status") == "failed":
        return dict(error=response["error"], no_robot_action_executed=True)
    result = compile_proposals(response, obs["tool_calibration"][camera], args["arm"], obs)
    write_json(folder / "compiled.json", result)
    return dict(camera=camera, tick=obs["tick"], input_audit=audit, **result)
