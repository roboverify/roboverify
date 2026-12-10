"""Gripper-site pose math for the Robotiq 2F-85 pad-centre site: robot grasp geometry and poses from a contact point
and axes."""
import numpy as np
from scipy.spatial.transform import Rotation

from ..robot.polaris_robot import (
    APPROACH_LOCAL,
    ARMS,
    FINGER_CLOSED,
    FINGERTIP_BEYOND_SITE_M,
    FULL_OPEN_SEPARATION,
    GEOMETRY_SOURCE,
    JAW_LOCAL,
    PAD_OFFSET,
)
from .measure import TOOLS as MEASURE_TOOLS
from .measure import V3, measure_pixels, schema, vector_between

CONTACT_OFFSET = PAD_OFFSET

TOOLS = MEASURE_TOOLS + [
    schema(
        "pose_from_contact_axes",
        "Compute a gripper-site pose for a model-chosen contact centre. Keep current orientation or specify world "
        "approach and jaw-opening directions; Python computes the quaternion. Uses the gripper geometry: approach is "
        "local +Z, finger travel is local +X, the gripper site is the nominal contact (finger pad) centre. Returns "
        "exact goal and next bounded segment; does not choose contact points or verify collision/grasp.",
        dict(
            arm=dict(type="string", enum=list(ARMS)),
            contact_position=V3,
            orientation_mode=dict(type="string", enum=["keep", "axes"]),
            approach_direction=V3,
            jaw_direction=V3,
        ),
        ["arm", "contact_position", "orientation_mode"],
    ),
    schema(
        "robot_grasp_geometry",
        "Read nominal robot geometry and current measured world approach/jaw axes. Nominal contact geometry is not "
        "calibrated pad separation or retention evidence.",
        {},
        [],
    ),
]


def current_rotation(obs, index):
    q = np.asarray(obs["eef_quaternions_wxyz"][index], float)
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def project(point, calibration):
    transform = np.asarray(calibration["cam2world_cv"], float)
    cv = transform[:3, :3].T @ (np.asarray(point) - transform[:3, 3])
    if cv[2] <= 0:
        return dict(pixel=None, in_front_of_camera=False, inside_image=False)
    pixel = np.asarray(calibration["intrinsic_cv"]) @ cv
    pixel = pixel[:2] / pixel[2]
    if "width" in calibration and "height" in calibration:
        inside = bool(0 <= pixel[0] < calibration["width"] and 0 <= pixel[1] < calibration["height"])
    else:
        inside = None
    return dict(
        pixel=pixel.tolist(),
        in_front_of_camera=True,
        inside_image=inside,
        depth_m=float(cv[2]),
        interpretation="Projection of nominal contact centre; not a detected object or contact",
    )


def axes_rotation(approach, jaw):
    """Rotation whose local approach/jaw axes map to the given world directions."""
    x = np.asarray(approach, float)
    y = np.asarray(jaw, float)
    assert x.shape == (3,) and y.shape == (3,) and np.isfinite(np.r_[x, y]).all()
    assert np.linalg.norm(x) > 1e-8
    x = x / np.linalg.norm(x)
    y = y - x * np.dot(x, y)
    assert np.linalg.norm(y) > 1e-8
    y = y / np.linalg.norm(y)
    world = np.column_stack([x, y, np.cross(x, y)])
    local = np.column_stack([APPROACH_LOCAL, JAW_LOCAL, np.cross(APPROACH_LOCAL, JAW_LOCAL)])
    return Rotation.from_matrix(world @ local.T)


def robot_grasp_geometry(obs):
    result = dict(
        robot="PolaRiS DROID: Franka Panda arm on a fixed base with a Robotiq 2F-85 gripper",
        frame="world",
        quaternion_order="wxyz",
        interface_point="gripper site (centre between the two finger pads)",
        approach_local_axis=APPROACH_LOCAL.tolist(),
        jaw_local_axis=JAW_LOCAL.tolist(),
        contact_offset_local_m=CONTACT_OFFSET.tolist(),
        nominal_full_open_separation_m=FULL_OPEN_SEPARATION,
        fingertip_extent_beyond_site_m=dict(
            FINGERTIP_BEYOND_SITE_M,
            note="the finger tips reach this far beyond the gripper site along the approach; they advance as the jaw "
            "closes",
        ),
        geometry_source=GEOMETRY_SOURCE + "; nominal geometry only",
        arms={},
    )
    for i, arm in enumerate(ARMS):
        r = current_rotation(obs, i)
        centre = np.asarray(obs["eef_positions"][i]) + r.apply(CONTACT_OFFSET)
        measured = obs["measured_grippers"][arm]
        closure = float(np.clip(measured["measured_joint_positions"][0] / FINGER_CLOSED, 0, 1))
        tip = FINGERTIP_BEYOND_SITE_M["open"] + (FINGERTIP_BEYOND_SITE_M["closed"] - FINGERTIP_BEYOND_SITE_M["open"]) * closure
        result["arms"][arm] = dict(
            approach_world=r.apply(APPROACH_LOCAL).tolist(),
            jaw_axis_world=r.apply(JAW_LOCAL).tolist(),
            nominal_contact_position=centre.tolist(),
            nominal_pad_aperture_m=measured.get("measured_finger_separation_m"),
            fingertip_tip_position=(centre + r.apply(APPROACH_LOCAL) * tip).tolist(),
            jaw_center_pixels={name: project(centre, cal) for name, cal in obs.get("tool_calibration", {}).items()},
            measured_grippers=measured,
        )
    return result


def pose_from_contact_axes(args, obs):
    i = list(ARMS).index(args["arm"])
    current = current_rotation(obs, i)
    if args["orientation_mode"] == "keep":
        goal = current
    else:
        assert args["orientation_mode"] == "axes"
        goal = axes_rotation(args["approach_direction"], args["jaw_direction"])
    point = np.asarray(args["contact_position"], float)
    assert point.shape == (3,) and np.isfinite(point).all()
    target = point - goal.apply(CONTACT_OFFSET)
    start = np.asarray(obs["eef_positions"][i])
    d = target - start
    distance = float(np.linalg.norm(d))
    rv = (goal * current.inv()).as_rotvec()
    angle = float(np.linalg.norm(rv))
    next_rotation = Rotation.from_rotvec(rv * min(1, 0.35 / max(angle, 1e-12))) * current
    return dict(
        desired_position=target.tolist(),
        desired_quaternion_wxyz=goal.as_quat()[[3, 0, 1, 2]].tolist(),
        next_position=(start + d * min(1, 0.05 / max(distance, 1e-12))).tolist(),
        next_quaternion_wxyz=next_rotation.as_quat()[[3, 0, 1, 2]].tolist(),
        requested_translation_m=distance,
        requested_rotation_rad=angle,
        geometry_source=GEOMETRY_SOURCE,
        contact_offset_local_m=CONTACT_OFFSET.tolist(),
        collision_or_grasp_verified=False,
    )


def execute(name, args, obs, depths):
    if name == "robot_grasp_geometry":
        return robot_grasp_geometry(obs)
    if name == "pose_from_contact_axes":
        return pose_from_contact_axes(args, obs)
    if name == "measure_pixels":
        return measure_pixels(args, obs, depths)
    if name == "vector_between":
        return vector_between(args)
    raise ValueError("Unknown read-only tool")
