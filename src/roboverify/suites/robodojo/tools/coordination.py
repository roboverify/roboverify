"""rigid_pair_target: poses for a model-chosen rigid motion of both end effectors (a two-hand carry); geometry only."""
import numpy as np
from scipy.spatial.transform import Rotation

from ..robot.arx_x5 import ARM_STEP_M, ARM_STEP_RAD, ARMS
from ..robot.motion_schedule import jacobian, matrix, pose
from .measure import V3, schema

TOOL = schema(
    "rigid_pair_target",
    "Calculate paired arm poses for a rigid motion YOU choose. Apply a world-frame translation and a rotation about a "
    "chosen world pivot to both measured end effectors, preserving their relative pose. Useful when both hands "
    "should carry one rigid item together. Returns the full desired poses and a common bounded next segment "
    "(5cm/0.35rad per arm). Does not choose the object, motion, grasp, jaw command, or handoff; does not execute "
    "or verify collision freedom.",
    dict(
        translation_world_m=V3,
        pivot_world_m=V3,
        rotation_axis_world=V3,
        rotation_rad=dict(type="number", minimum=-float(np.pi), maximum=float(np.pi)),
    ),
    ["translation_world_m", "pivot_world_m", "rotation_axis_world", "rotation_rad"],
)


def execute(args, observation):
    translation = np.asarray(args["translation_world_m"], float)
    pivot = np.asarray(args["pivot_world_m"], float)
    axis = np.asarray(args["rotation_axis_world"], float)
    angle = float(args["rotation_rad"])
    assert all(v.shape == (3,) and np.isfinite(v).all() for v in [translation, pivot, axis])
    assert np.isfinite(angle) and abs(angle) <= np.pi
    if angle == 0:
        rotation = Rotation.identity()
    else:
        assert np.linalg.norm(axis) > 1e-12, "Nonzero rotation requires a nonzero axis"
        rotation = Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle)
    full = np.eye(4)
    full[:3, :3] = rotation.as_matrix()
    full[:3, 3] = pivot + translation - rotation.apply(pivot)
    starts = [matrix(p, q) for p, q in zip(observation["eef_positions"], observation["eef_quaternions_wxyz"])]
    assert len(starts) == 2
    w = rotation.as_rotvec()
    v = np.linalg.solve(jacobian(w), full[:3, 3])
    speeds = [np.linalg.norm(np.cross(w, t[:3, 3]) + v) for t in starts]
    fraction = min(1.0, ARM_STEP_M / max(max(speeds), 1e-12), ARM_STEP_RAD / max(np.linalg.norm(w), 1e-12))
    segment = np.eye(4)
    segment[:3, :3] = Rotation.from_rotvec(fraction * w).as_matrix()
    segment[:3, 3] = jacobian(fraction * w) @ (fraction * v)
    return dict(
        desired_targets={arm: pose(full @ start) for arm, start in zip(ARMS, starts)},
        next_targets={arm: pose(segment @ start) for arm, start in zip(ARMS, starts)},
        common_progress_fraction=float(fraction),
        relative_pose_preserved=True,
        gripper_commands_unchanged_by_tool=True,
        interpretation="Paired pose geometry only; model chooses whether common rigid motion fits the observed "
        "interaction. No action executed, no object retention or task success established.",
    )
