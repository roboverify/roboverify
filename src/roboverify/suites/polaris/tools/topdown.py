"""Top-down parallel-jaw grasp options from a model-selected region, adapted from ORA's PcaTopDownGraspProposer
(Apache-2.0) with a support-aware contact height and Robotiq 2F-85 finger geometry.

The jaw axis comes from the principal horizontal axes of the target cloud; the contact centre sits at the object's
mid-height above the surrounding support (read from scene depth), at most ``top_clearance`` below its robust top.
"""
import hashlib
import json
import math

import numpy as np

from ..robot.polaris_robot import ARMS
from .grasp_geometry import decode, request_from_polygon
from .measure import CAMERAS
from .pose import CONTACT_OFFSET, pose_from_contact_axes

BACKEND_ID = "pca_topdown_parallel_jaw"
BACKEND_VERSION = "v1"
COMPILER_ID = "contact_graspnet_to_polaris_robotiq_pad_site_topdown_v1"
HEIGHT_RULE = "support_aware_mid_height_v1"

MAXIMUM_OPENING_M = 0.083
APERTURE_CLEARANCE_M = 0.006
CONTROLLED_POINT_TO_CONTACT_M = 0.0  # the grip site is the finger-pad centre
FINGERTIP_BEYOND_CONTACT_M = 0.017
SURFACE_PERCENTILE = 95.0
TOP_CLEARANCE_M = 0.02
TABLE_CLEARANCE_M = 0.003
PREGRASP_STANDOFF_M = 0.04
MAXIMUM_CANDIDATES = 2

SUPPORT_RING_M = (0.01, 0.06)
SUPPORT_MINIMUM_POINTS = 16
SUPPORT_PERCENTILE = 30.0


def _canonical_hash(value):
    encoded = json.dumps(dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _canonical_axis(axis):
    value = np.asarray(axis, dtype=np.float64)
    value = value / np.linalg.norm(value)
    if value[0] < -1e-9 or (abs(value[0]) <= 1e-9 and value[1] < 0):
        value = -value
    return value


def support_plane_z(target_world, scene_world):
    """Support height around the target footprint from public scene depth, or None."""
    target = np.asarray(target_world, dtype=np.float64)
    scene = np.asarray(scene_world, dtype=np.float64).reshape(-1, 3)
    scene = scene[np.isfinite(scene).all(axis=1)]
    if len(target) < 3 or len(scene) < SUPPORT_MINIMUM_POINTS:
        return None
    low = np.percentile(target[:, :2], 2, axis=0)
    high = np.percentile(target[:, :2], 98, axis=0)
    outside = np.maximum(np.maximum(low - scene[:, :2], 0.0), np.maximum(scene[:, :2] - high, 0.0))
    distance = np.linalg.norm(outside, axis=1)
    top = float(np.percentile(target[:, 2], 95))
    ring = (distance > SUPPORT_RING_M[0]) & (distance <= SUPPORT_RING_M[1]) & (scene[:, 2] <= top)
    if int(np.count_nonzero(ring)) < SUPPORT_MINIMUM_POINTS:
        return None
    # The support cannot lie above the lowest visible part of the target.
    return min(float(np.percentile(scene[ring, 2], SUPPORT_PERCENTILE)), float(np.percentile(target[:, 2], 5)))


def contact_height(target_world, scene_points_camera_m, camera_to_world):
    scene = np.asarray(scene_points_camera_m, dtype=np.float64).reshape(-1, 3)
    transform = np.asarray(camera_to_world, dtype=np.float64)
    scene_world = (transform @ np.column_stack([scene, np.ones(len(scene))]).T).T[:, :3]
    target = np.asarray(target_world, dtype=np.float64)
    top = float(np.percentile(target[:, 2], SURFACE_PERCENTILE))
    support = support_plane_z(target, scene_world)
    if support is None:
        mid = float((np.percentile(target[:, 2], 5) + np.percentile(target[:, 2], 95)) / 2)
        floor = None
    else:
        mid = (support + top) / 2
        floor = support + FINGERTIP_BEYOND_CONTACT_M + TABLE_CLEARANCE_M
    centre = max(mid, top - TOP_CLEARANCE_M)
    if floor is not None:
        centre = max(centre, floor)
    fingertip = centre - FINGERTIP_BEYOND_CONTACT_M
    return {
        "height_rule": HEIGHT_RULE,
        "contact_centre_z_m": centre,
        "robust_top_z_m": top,
        "support_z_m": support,
        "support_source": "scene_depth_ring" if support is not None else "unavailable_target_extent_only",
        "mid_height_z_m": mid,
        "fingertip_z_m": fingertip,
        # Fingertips at or above the robust top close on air.
        "reaches_object": fingertip < top,
    }


def topdown_options(scene_points_camera_m, target_points_camera_m, camera_to_world, max_candidates):
    points_camera = np.asarray(target_points_camera_m, dtype=np.float64)
    transform = np.asarray(camera_to_world, dtype=np.float64)
    if points_camera.ndim != 2 or points_camera.shape[1] != 3:
        raise ValueError("grasp proposal requires Nx3 target points")
    if transform.shape != (4, 4):
        raise ValueError("grasp proposal requires one 4x4 camera-to-world transform")
    points = (transform @ np.column_stack([points_camera, np.ones(len(points_camera))]).T).T[:, :3]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 16:
        raise ValueError("grasp proposal has too few valid target points")
    low = np.percentile(points, 2, axis=0)
    high = np.percentile(points, 98, axis=0)
    filtered = points[np.all((points >= low) & (points <= high), axis=1)]
    if len(filtered) < 16:
        filtered = points
    xy = filtered[:, :2]
    covariance = np.cov(xy - np.mean(xy, axis=0), rowvar=False)
    if covariance.shape != (2, 2) or not np.isfinite(covariance).all():
        raise ValueError("target geometry has invalid horizontal covariance")
    values, vectors = np.linalg.eigh(covariance)
    minor = _canonical_axis(vectors[:, int(np.argmin(values))])
    axis_options = []
    for angle in (0.0, math.pi / 4, -math.pi / 4, math.pi / 2):
        c, s = math.cos(angle), math.sin(angle)
        axis_options.append(_canonical_axis(np.asarray([c * minor[0] - s * minor[1], s * minor[0] + c * minor[1]])))

    approach = np.asarray([0.0, 0.0, -1.0])
    center = np.median(filtered, axis=0)
    height = contact_height(filtered, scene_points_camera_m, transform)
    center[2] = height["contact_centre_z_m"]
    max_candidates = min(max_candidates, MAXIMUM_CANDIDATES)
    center = center - approach * CONTROLLED_POINT_TO_CONTACT_M
    hover = center - approach * PREGRASP_STANDOFF_M

    candidates = []
    rejected = []
    for option_index, axis_xy in enumerate(axis_options):
        projection = xy @ axis_xy
        required = float(np.percentile(projection, 98) - np.percentile(projection, 2) + APERTURE_CLEARANCE_M)
        jaw = np.asarray([axis_xy[0], axis_xy[1], 0.0])
        reasons = []
        if required > MAXIMUM_OPENING_M:
            reasons.append("aperture_exceeds_embodiment_limit")
        if not height["reaches_object"]:
            reasons.append("fingertips_above_robust_top")
        identity = {
            "target_ref": "model_polygon",
            "center": [round(float(x), 9) for x in center],
            "jaw": [round(float(x), 9) for x in jaw],
            "approach": approach.tolist(),
            "required_aperture_m": round(required, 9),
            "backend": BACKEND_ID,
            "version": BACKEND_VERSION,
            "compiler": COMPILER_ID,
        }
        candidate_id = "grasp-" + _canonical_hash(identity)[:24]
        if reasons:
            rejected.append(
                {
                    "candidate_id": candidate_id,
                    "reasons": reasons,
                    "required_opening_m": required,
                    "maximum_opening_m": MAXIMUM_OPENING_M,
                    "limit_semantics": "compiler_admission_not_measured_physical_aperture",
                }
            )
            continue
        candidates.append(
            {
                "candidate_id": candidate_id,
                "source_index": option_index,
                "grasp_center_xyz_m": [float(x) for x in center],
                "pregrasp_center_xyz_m": [float(x) for x in hover],
                "approach_world": approach.tolist(),
                "jaw_world": [float(x) for x in jaw],
                "gripper_opening_m": required,
                "backend_score": max(0.0, 1.0 - required / MAXIMUM_OPENING_M),
                "pose_convention": "pca_topdown_parallel_jaw_center_v1",
                "topdown_height": dict(height),
                "checks": {
                    "workspace": "passed",
                    "aperture": "passed",
                    "ik": "not_checked",
                    "collision": "not_checked",
                },
                "execution_ready": False,
            }
        )
    candidates.sort(key=lambda item: (-float(item["backend_score"]), item["candidate_id"]))
    candidates = candidates[:max_candidates]
    for rank, candidate in enumerate(candidates):
        candidate["rank"] = rank
    metadata = {
        "model": {
            "family": "deterministic_pca_test_double",
            "source_commit": "repository-source",
            "checkpoint_sha256": "not_applicable",
        },
        "target_point_count": int(len(points)),
        "filtered_point_count": int(len(filtered)),
        "rejected": rejected,
        "warning": "geometric candidates are not IK or collision qualified",
    }
    return candidates, metadata


def propose(args, obs, depths):
    """Top-down options for a polygon, converted to Robotiq pad-centre gripper-site poses."""
    camera = args["camera"]
    arm = args["arm"]
    assert camera in CAMERAS and arm in ARMS
    assert type(args["max_candidates"]) is int and 1 <= args["max_candidates"] <= 2
    calibration = obs["tool_calibration"][camera]
    payload, audit = request_from_polygon(
        depths[camera], calibration, args["polygon"], args["max_candidates"], seed=obs["tick"]
    )
    scene = decode(payload["scene_points_npy_base64"])
    target = decode(payload["target_points_npy_base64"])
    transform = np.asarray(calibration["cam2world_cv"], float)
    assert transform.shape == (4, 4) and np.isfinite(transform).all()
    assert np.allclose(transform[3], [0, 0, 0, 1])
    assert np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
    assert np.linalg.det(transform[:3, :3]) > 0.999
    options, metadata = topdown_options(scene, target, transform, args["max_candidates"])
    results = []
    for option in options:
        approach = np.asarray(option["approach_world"])
        controlled = np.asarray(option["grasp_center_xyz_m"])
        contact = controlled + approach * float(CONTACT_OFFSET[2])
        geometry = pose_from_contact_axes(
            dict(
                arm=arm,
                contact_position=contact.tolist(),
                orientation_mode="axes",
                approach_direction=approach.tolist(),
                jaw_direction=option["jaw_world"],
            ),
            obs,
        )
        assert np.allclose(geometry["desired_position"], controlled, atol=1e-8)
        results.append(
            dict(
                candidate_id=option["candidate_id"],
                family="public_rgbd_geometric_topdown",
                contact_baseline=contact.tolist(),
                approach_world=approach.tolist(),
                jaw_world=option["jaw_world"],
                pregrasp_position=option["pregrasp_center_xyz_m"],
                predicted_opening_m=option["gripper_opening_m"],
                predicted_opening_source="Visible polygon width plus clearance; the Robotiq 2F-85 jaw command is binary",
                geometry_score=option["backend_score"],
                height_evidence=option.get("topdown_height"),
                **geometry,
            )
        )
    return dict(
        camera=camera,
        tick=obs["tick"],
        arm=arm,
        input_audit=audit,
        candidates=results,
        source=dict(
            repository="hao-ai-lab/ORA",
            commit="4d7a26f7c52a18a9f1af292e967aa8b7a526ac61",
            method="PcaTopDownGraspProposer with the X5 support-aware rule on Robotiq 2F-85 finger geometry",
        ),
        backend_metadata=metadata,
        workspace_ik_collision_checked=False,
        retention_verified=False,
        interpretation="Geometric options only. Visible polygon is not verified segmentation; width score is not "
        "success probability. No robot action executed.",
    )
