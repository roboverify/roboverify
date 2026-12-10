"""propose_point_grasps: a model-chosen pixel -> RGB-D mask with an inspectable preview -> top-down grasp options."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from roboverify.files import write_json
from ..robot.polaris_robot import ARMS
from .measure import CAMERAS, schema
from .segmentation import DepthPromptSegmenter
from .topdown import propose

TOOL = schema(
    "propose_point_grasps",
    "Select a pixel inside the visible object to obtain an inspectable RGBD segmentation preview and optional "
    "ORA top-down grasp geometry. Uses a depth/GrabCut baseline, not semantic recognition. "
    "Inspect the returned mask image before using geometry: it may include background or miss occluded parts. "
    "The model chooses the object, candidate, grip command and next action; the tool executes no motion.",
    dict(
        camera=dict(type="string", enum=CAMERAS),
        arm=dict(type="string", enum=list(ARMS)),
        point_uv=dict(type="array", minItems=2, maxItems=2, items=dict(type="integer")),
        max_candidates=dict(type="integer", minimum=1, maximum=2),
    ),
    ["camera", "arm", "point_uv", "max_candidates"],
)


def execute(args, obs, depths, directory):
    camera = args["camera"]
    assert camera in CAMERAS
    point = args["point_uv"]
    assert isinstance(point, list) and len(point) == 2 and all(type(v) is int for v in point)
    root = Path(directory)
    rgb = np.asarray(Image.open(root / f"current_{camera}.png").convert("RGB"))
    depth = np.asarray(depths[camera])
    identity = dict(
        arguments=args,
        tick=obs["tick"],
        rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest(),
    )
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = root / "point-grasp-tool" / digest
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "response.json").exists():
        return json.loads((folder / "response.json").read_text())

    mask, metadata = DepthPromptSegmenter().segment(rgb_u8=rgb, depth_m=depth, point_uv=tuple(point))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    epsilon = 0.001 * cv2.arcLength(contour, True)
    for _ in range(40):
        polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(polygon) <= 32:
            break
        epsilon *= 1.3
    assert 3 <= len(polygon) <= 32, "Segment outline cannot be represented by current geometry interface"
    geometry = propose(
        dict(camera=camera, arm=args["arm"], polygon=polygon.tolist(), max_candidates=args["max_candidates"]),
        obs,
        depths,
    )

    Image.fromarray(mask.astype(np.uint8) * 255).save(folder / "mask.png")
    preview = rgb.copy()
    preview[mask] = (0.65 * preview[mask] + 0.35 * np.array([255, 60, 30])).astype(np.uint8)
    preview = Image.fromarray(preview)
    u, v = point
    ImageDraw.Draw(preview).ellipse((u - 4, v - 4, u + 4, v + 4), outline="cyan", width=2)
    preview.save(folder / "preview.png")

    result = dict(
        **geometry,
        segmentation=dict(
            method="ORA DepthPromptSegmenter depth/GrabCut baseline",
            point_uv=point,
            mask_pixels=int(mask.sum()),
            outline=polygon.tolist(),
            outline_is_approximate=True,
            semantic_identity_verified=False,
            **metadata,
        ),
        preview_image_path=(folder / "preview.png").relative_to(root).as_posix(),
        preview_meaning="Tinted area is estimated foreground; cyan circle is the model-selected pixel. Inspect for "
        "missed object parts/background.",
        no_robot_action_executed=True,
    )
    write_json(folder / "request.json", identity)
    write_json(folder / "response.json", result)
    return result
