"""Camera calibration and render synchronisation for RoboDojo's tiled cameras, adapted from ORA (Apache-2.0).

Intrinsics and the optical pose are read from each camera's own render product (CameraParams annotator); before an
observation is read, delayed render frames are drained without stepping physics until all cameras show the current
physics frame.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def renderer_intrinsics(parameters: dict[str, Any], resolution: tuple[int, int]) -> np.ndarray:
    """Convert the actual centered pinhole render projection to pixel units."""
    width, height = resolution
    observed = tuple(int(value) for value in parameters["renderProductResolution"])
    projection = np.asarray(parameters["cameraProjection"], dtype=np.float64).reshape(4, 4)
    if (
        parameters.get("cameraModel") != "pinhole"
        or observed != resolution
        or not np.isfinite(projection).all()
        or min(width, height) <= 0
        or projection[0, 0] <= 0
        or projection[1, 1] <= 0
        or not np.allclose(projection[2, :2], 0, atol=1e-8)
        or not np.allclose(parameters["cameraApertureOffset"], 0, atol=1e-8)
    ):
        raise ValueError("original camera render projection differs from the centered pinhole binding")
    return np.array(
        [[projection[0, 0] * width / 2, 0, width / 2], [0, projection[1, 1] * height / 2, height / 2], [0, 0, 1]]
    )


def attach_camera_parameters(manager: Any) -> None:
    """Observe calibration on each original single-camera render product."""
    import omni.replicator.core as rep

    if manager.num_envs != 1 or len(manager.tiled_cameras) != 3:
        raise ValueError("camera calibration requires three original single-camera products")
    for view in manager.tiled_cameras:
        annotator = rep.AnnotatorRegistry.get_annotator("CameraParams")
        annotator.attach([view._render_product_path])
        view._harness_camera_params = annotator
        for name, attribute in (
            ("IsaacReadSimulationTime", "_harness_simulation_time"),
            ("ReferenceTime", "_harness_reference_time"),
        ):
            clock = rep.AnnotatorRegistry.get_annotator(name)
            clock.attach([view._render_product_path])
            setattr(view, attribute, clock)


def synchronize_render_products(
    *,
    manager: Any,
    render: Any,
    physics_clock: Any,
    simulation_time: Any,
    physical_poses: Any,
    output_root: Path,
    max_renders: int = 8,
) -> dict[str, Any]:
    """Drain delayed render frames without taking a physics step.

    A camera is current when its ``IsaacReadSimulationTime`` annotator time equals the simulation clock, all cameras
    share one reference time and their rendered poses match the physical camera poses.
    """
    initial_step = physics_clock()
    expected_time = float(simulation_time())
    if (
        manager.num_envs != 1
        or len(manager.tiled_cameras) != 3
        or not np.isfinite(expected_time)
    ):
        raise ValueError("render synchronization requires three cameras and a finite simulation clock")
    record = {
        "schema": "robodojo-render-synchronization",
        "physics_step": initial_step,
        "simulation_time_s": expected_time,
        "matched": False,
        "samples": [],
    }
    try:
        for index in range(max_renders):
            render()
            if physics_clock() != initial_step or float(simulation_time()) != expected_time:
                raise ValueError("camera synchronization advanced physics")
            cameras = []
            poses = physical_poses()
            for view, physical in zip(manager.tiled_cameras, poses, strict=True):
                timestamp = view._harness_simulation_time.get_data()
                reference = view._harness_reference_time.get_data()
                rendered = renderer_camera_pose(view._harness_camera_params.get_data(), np.zeros(3))
                cameras.append(
                    {
                        "render_product": str(view._render_product_path),
                        "simulation_time_s": float(timestamp["simulationTime"]),
                        "optical_pose_max_abs_error": float(np.max(np.abs(rendered - physical))),
                        "reference_time": [
                            int(reference["referenceTimeNumerator"]),
                            int(reference["referenceTimeDenominator"]),
                        ],
                    }
                )
            record["samples"].append({"render_call": index + 1, "cameras": cameras})
            current = all(
                np.isfinite(row["simulation_time_s"]) and abs(row["simulation_time_s"] - expected_time) <= 1e-6
                for row in cameras
            )
            same_frame = len({tuple(row["reference_time"]) for row in cameras}) == 1
            aligned = all(row["optical_pose_max_abs_error"] <= 1e-4 for row in cameras)
            # The pinned headless SDK can stamp the current time while its
            # scene transforms still belong to the previous render. Flush that
            # first frame even when all camera mounts happened to stay still.
            if index >= 1 and current and same_frame and aligned:
                record["matched"] = True
                return record
        raise TimeoutError("camera render products did not reach the current physics frame")
    finally:
        with (output_root / "render-synchronization.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")


def renderer_camera_pose(parameters: dict[str, Any], origin: Any) -> np.ndarray:
    """Read the rendered CV optical pose in episode-local coordinates."""
    view = np.asarray(parameters["cameraViewTransform"], dtype=np.float64).reshape(4, 4).T
    pose = np.linalg.inv(np.diag([1.0, -1.0, -1.0, 1.0]) @ view)
    pose[:3, 3] -= np.asarray(origin, dtype=np.float64)
    if not np.isfinite(pose).all():
        raise ValueError("rendered camera pose is not finite")
    return pose


def physical_camera_pose(camera: Any, *, use_fabric: bool) -> np.ndarray:
    """Read the actual optical prim from the active physical transform store."""

    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    positions, orientations = camera._prim_view.get_world_poses(usd=not use_fabric)
    w, x, y, z = array(orientations)[0]
    pose = np.eye(4)
    pose[:3, 3] = array(positions)[0]
    pose[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return pose @ np.diag([1.0, -1.0, -1.0, 1.0])
