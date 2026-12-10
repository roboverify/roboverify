"""Point clouds from a model-selected pixel polygon and conversion of Contact-GraspNet grasps to Robotiq pad-centre
gripper-site poses.

The conversion follows ORA's contact_graspnet_to_robosuite_panda_grip_site_v2 identity (approach = local +Z,
jaw = local +X): the Panda-trained Contact-GraspNet contact centre, 0.097 - 0.0036 = 0.0934 m along the approach from
the gripper origin, becomes the Robotiq pad-centre site.
"""
import base64
import io

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .pose import CONTACT_OFFSET, pose_from_contact_axes


def encode(array):
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode(text):
    return np.load(io.BytesIO(base64.b64decode(text, validate=True)), allow_pickle=False)


def request_from_polygon(depth, calibration, polygon, max_candidates=5, seed=0):
    """Scene and target point clouds (camera frame) for a polygon supplied by the model."""
    depth = np.asarray(depth)
    assert depth.ndim == 2
    points = np.asarray(polygon)
    assert points.ndim == 2 and points.shape[1] == 2 and 3 <= len(points) <= 32
    assert np.isfinite(points).all() and np.equal(points, np.round(points)).all()
    h, w = depth.shape
    assert (points >= 0).all() and (points[:, 0] < w).all() and (points[:, 1] < h).all()
    assert type(max_candidates) is int and 1 <= max_candidates <= 5
    assert type(seed) is int and 0 <= seed < 2**32
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], 1)
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    k = np.asarray(calibration["intrinsic_cv"], float)
    rays = np.linalg.solve(k, np.stack([u, v, np.ones_like(u)]))
    cloud = (rays * depth[v, u]).T.astype(np.float32)
    target = cloud[mask[v, u] > 0]
    assert len(target) >= 16, "Selected polygon contains fewer than 16 valid depth points"
    payload = dict(
        schema="ora.model-service.grasp-proposals-request.v1",
        scene_points_npy_base64=encode(cloud),
        target_points_npy_base64=encode(target),
        max_candidates=max_candidates,
        forward_passes=1,
        seed=seed,
    )
    audit = dict(
        scene_points=len(cloud),
        target_points=len(target),
        polygon=points.tolist(),
        target_source="model-selected pixel polygon; no semantic segmentation",
    )
    return payload, audit


def compile_proposals(response, calibration, arm, observation):
    assert response["schema"] == "ora.model-service.grasp-proposals.v1"
    poses = decode(response["poses_camera_npy_base64"])
    scores = decode(response["scores_npy_base64"]).reshape(-1)
    widths = decode(response["openings_m_npy_base64"]).reshape(-1)
    assert poses.shape == (len(scores), 4, 4) and len(scores) == len(widths) <= 5
    assert np.isfinite(poses).all() and np.isfinite(scores).all() and np.isfinite(widths).all()
    transform = np.asarray(calibration["cam2world_cv"], float)
    assert transform.shape == (4, 4) and np.allclose(transform[3], [0, 0, 0, 1])
    assert np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
    output = []
    for index, (pose, score, width) in enumerate(zip(poses, scores, widths)):
        assert np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
        assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
        assert np.linalg.det(pose[:3, :3]) > 0.999
        world = transform @ pose
        origin = world[:3, 3]
        approach = world[:3, 2]
        jaw = world[:3, 0]
        baseline = origin + 0.1034 * approach
        # ORA Panda identity: grip site 0.097 m along the approach from the Contact-GraspNet origin, pad centre 3.6 mm
        # behind it; the Robotiq site is that pad centre.
        grip = origin + 0.097 * approach
        geometry = pose_from_contact_axes(
            dict(
                arm=arm,
                contact_position=(grip - 0.0036 * approach).tolist(),
                orientation_mode="axes",
                approach_direction=approach.tolist(),
                jaw_direction=jaw.tolist(),
            ),
            observation,
        )
        rotation = Rotation.from_quat(np.asarray(geometry["desired_quaternion_wxyz"])[[1, 2, 3, 0]])
        assert np.allclose(
            geometry["desired_position"], origin + 0.0934 * approach - rotation.apply(CONTACT_OFFSET), atol=1e-6
        )
        output.append(
            dict(
                candidate_id=index,
                backend_score=float(score),
                predicted_opening_m=float(width),
                predicted_opening_source="Panda-trained width head; the Robotiq 2F-85 jaw command is binary",
                contact_baseline=baseline.tolist(),
                approach_world=approach.tolist(),
                jaw_world=jaw.tolist(),
                pregrasp_position=(np.asarray(geometry["desired_position"]) - 0.04 * approach).tolist(),
                **geometry,
            )
        )
    return dict(
        candidates=output,
        model=response["model"],
        input_regime=response.get("input_regime"),
        interpretation="Learned geometric proposals; collision, reachability and retained grasp are not verified",
    )
