"""Execution of one round's action over SEGMENT controls, as per-control link6 pose targets for both arms.

* Jaw timing: "with_motion" applies the jaw command immediately, "after_pose" once the requested pose is reached,
  "before_motion" holds the starting arm pose until the measured jaw arrives or settles.
* Each arm tracks its round target directly.
* When both targets are the same rigid transform of both current poses (a two-hand carry), the arms follow one
  shared path and advance only while both track it; an unfinished shared path continues into the next round if the
  model repeats the same endpoints.
"""
import copy

import numpy as np
from scipy.spatial.transform import Rotation

from .arx_x5 import ARMS, PAIR_STEP_M, PAIR_STEP_RAD, POSITION_TOLERANCE, ROTATION_TOLERANCE


def rotation_error(q, cq):
    q = np.asarray(q, float)
    cq = np.asarray(cq, float)
    return float((Rotation.from_quat(q[[1, 2, 3, 0]]) * Rotation.from_quat(cq[[1, 2, 3, 0]]).inv()).magnitude())


def matrix(position, quaternion):
    q = np.asarray(quaternion, float)
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    t[:3, 3] = position
    return t


def pose(t):
    return dict(
        position=t[:3, 3].tolist(), quaternion_wxyz=Rotation.from_matrix(t[:3, :3]).as_quat()[[3, 0, 1, 2]].tolist()
    )


def _skew(w):
    x, y, z = w
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])


def jacobian(w):
    """Left Jacobian of SO(3), used to move a rigid transform along its screw path."""
    theta = np.linalg.norm(w)
    k = _skew(w)
    if theta < 1e-5:
        return np.eye(3) + 0.5 * k + (k @ k) / 6
    return np.eye(3) + (1 - np.cos(theta)) / theta**2 * k + (theta - np.sin(theta)) / theta**3 * (k @ k)


class JawSchedule:
    """with_motion / after_pose jaw timing."""

    def __init__(self, targets, obs, position_tolerance=POSITION_TOLERANCE, rotation_tolerance=ROTATION_TOLERANCE):
        self.targets = copy.deepcopy(targets)
        self.position_tolerance = position_tolerance
        self.rotation_tolerance = rotation_tolerance
        self.controls = 0
        self.arms = {}
        for arm in ARMS:
            timing = targets[arm].get("gripper_timing", "with_motion")
            assert timing in ["with_motion", "after_pose"]
            self.arms[arm] = dict(
                timing=timing,
                initial_opening=float(obs["measured_grippers"][arm]["commanded_normalized_opening"]),
                jaw_command_started_at_control=None,
            )

    def command(self, obs):
        result = copy.deepcopy(self.targets)
        for i, arm in enumerate(ARMS):
            state = self.arms[arm]
            target = result[arm]
            error = float(np.linalg.norm(np.asarray(target["position"]) - obs["eef_positions"][i]))
            angle = rotation_error(target["quaternion_wxyz"], obs["eef_quaternions_wxyz"][i])
            state.update(last_position_error_m=error, last_rotation_error_rad=angle)
            if state["jaw_command_started_at_control"] is None:
                reached = error <= self.position_tolerance and angle <= self.rotation_tolerance
                if state["timing"] == "with_motion" or reached:
                    state["jaw_command_started_at_control"] = self.controls
            if state["jaw_command_started_at_control"] is None:
                target["gripper_opening"] = state["initial_opening"]
                target["gripper_closed"] = target["gripper_opening"] < 0.5
            target.pop("gripper_timing", None)
        self.controls += 1
        return result

    def receipt(self):
        return dict(
            controls=self.controls,
            arms=copy.deepcopy(self.arms),
            interpretation="Controller timing and robot pose tracking only; not evidence of object retention",
        )


class PreclosureSchedule:
    """before_motion jaw timing: hold the starting pose until the measured jaw arrives or settles."""

    def __init__(self, targets, observation, tolerance=0.03, still_tolerance=0.005, still_steps=3):
        self.targets = copy.deepcopy(targets)
        self.start = copy.deepcopy(observation)
        self.tolerance = tolerance
        self.still_tolerance = still_tolerance
        self.still_steps = still_steps
        self.controls = 0
        self.arms = {}
        for arm in ARMS:
            opening = float(observation["measured_grippers"][arm]["measured_normalized_opening"])
            self.arms[arm] = dict(last=opening, still=0, motion_started_at=None, jaw_outcome=None)

    def command(self, observation):
        result = copy.deepcopy(self.targets)
        for index, arm in enumerate(ARMS):
            state = self.arms[arm]
            current = float(observation["measured_grippers"][arm]["measured_normalized_opening"])
            if self.controls:
                state["still"] = state["still"] + 1 if abs(current - state["last"]) < self.still_tolerance else 0
            state["last"] = current
            if state["motion_started_at"] is None:
                if abs(current - self.targets[arm]["gripper_opening"]) <= self.tolerance:
                    state.update(motion_started_at=self.controls, jaw_outcome="arrived")
                elif state["still"] >= self.still_steps:
                    state.update(motion_started_at=self.controls, jaw_outcome="settled_short_of_target")
            if state["motion_started_at"] is None:
                result[arm]["position"] = copy.deepcopy(self.start["eef_positions"][index])
                result[arm]["quaternion_wxyz"] = copy.deepcopy(self.start["eef_quaternions_wxyz"][index])
            result[arm].pop("gripper_timing", None)
        self.controls += 1
        return result

    def receipt(self):
        return dict(
            controls=self.controls,
            arms=copy.deepcopy(self.arms),
            interpretation="Measured jaw timing only; arrival or stall is not a grasp/retention verdict",
        )


class CoupledPoseSchedule:
    """Shared SE(3) path for a rigid pair of arm targets; progress waits for both arms to track it."""

    def __init__(self, targets, observation, translation_step=PAIR_STEP_M, rotation_step=PAIR_STEP_RAD):
        self.targets = copy.deepcopy(targets)
        self.start = [matrix(p, q) for p, q in zip(observation["eef_positions"], observation["eef_quaternions_wxyz"])]
        self.ends = [matrix(targets[a]["position"], targets[a]["quaternion_wxyz"]) for a in ARMS]
        transforms = [end @ np.linalg.inv(start) for end, start in zip(self.ends, self.start)]
        mismatch = np.linalg.inv(transforms[0]) @ transforms[1]
        self.agreement = dict(
            translation_m=float(np.linalg.norm(mismatch[:3, 3])),
            rotation_rad=float(Rotation.from_matrix(mismatch[:3, :3]).magnitude()),
        )
        # Numerical agreement recognises a common transform, not task success.
        self.coupled = self.agreement["translation_m"] < 1e-4 and self.agreement["rotation_rad"] < 1e-3
        self.alpha = 0.0
        self.commanded = [t.copy() for t in self.start]
        self.calls = 0
        self.waits = 0
        self.last_errors = []
        self.w = Rotation.from_matrix(transforms[0][:3, :3]).as_rotvec()
        self.v = np.linalg.solve(jacobian(self.w), transforms[0][:3, 3])
        # The translational speed includes rotation about a remote pivot.
        speeds = [np.linalg.norm(np.cross(self.w, t[:3, 3]) + self.v) for t in self.start]
        self.increment = min(
            1.0, translation_step / max(max(speeds), 1e-12), rotation_step / max(np.linalg.norm(self.w), 1e-12)
        )

    def command(self, observation):
        self.calls += 1
        if not self.coupled:
            return copy.deepcopy(self.targets)
        measured = [matrix(p, q) for p, q in zip(observation["eef_positions"], observation["eef_quaternions_wxyz"])]
        self.last_errors = [
            dict(
                translation_m=float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
                rotation_rad=float(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()),
            )
            for a, b in zip(measured, self.commanded)
        ]
        settled = all(e["translation_m"] <= 0.002 and e["rotation_rad"] <= 0.01 for e in self.last_errors)
        if settled:
            self.alpha = min(1.0, self.alpha + self.increment)
        else:
            self.waits += 1
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_rotvec(self.alpha * self.w).as_matrix()
        transform[:3, 3] = jacobian(self.alpha * self.w) @ (self.alpha * self.v)
        self.commanded = [transform @ start for start in self.start]
        if self.alpha == 1.0:
            # The exact model endpoints after the common path; their numerical mismatch is in the receipt.
            self.commanded = [t.copy() for t in self.ends]
            return copy.deepcopy(self.targets)
        result = copy.deepcopy(self.targets)
        for arm, t in zip(ARMS, self.commanded):
            result[arm].update(pose(t))
        return result

    def receipt(self):
        return dict(
            coupled=self.coupled,
            common_transform_agreement=self.agreement,
            progress_fraction=self.alpha,
            increment_fraction=self.increment,
            calls=self.calls,
            wait_controls=self.waits,
            measured_tracking_errors=self.last_errors,
            model_endpoints_unchanged=True,
            scope="Shared geometric interpolation and measured tracking; no object identity, grasp choice or "
            "success predicate",
        )


class MotionSchedule:
    def __init__(self, targets, observation):
        self.before_arms = {a for a in ARMS if targets[a].get("gripper_timing") == "before_motion"}
        immediate = copy.deepcopy(targets)
        for a in self.before_arms:
            immediate[a]["gripper_timing"] = "with_motion"
        self.jaws = JawSchedule(immediate, observation)
        self.sequence = PreclosureSchedule(targets, observation) if self.before_arms else None
        self.initial = copy.deepcopy(observation)
        self.poses = CoupledPoseSchedule(targets, observation)
        self.feedback_boundary = None

    @property
    def holding_for_jaws(self):
        return any(self.sequence.arms[a]["motion_started_at"] is None for a in self.before_arms)

    def command(self, observation):
        result = self.jaws.command(observation)
        if self.before_arms:
            staged = self.sequence.command(observation)
            for arm in self.before_arms:
                for key in ("position", "quaternion_wxyz"):
                    result[arm][key] = staged[arm][key]
        # Jaw timing compares with the round's final pose, never with a point on the shared path.
        if self.poses.coupled and self.holding_for_jaws:
            # Keep the pair at its starting poses while a preclosing jaw settles; the shared path does not advance.
            for index, arm in enumerate(ARMS):
                result[arm]["position"] = list(self.initial["eef_positions"][index])
                result[arm]["quaternion_wxyz"] = list(self.initial["eef_quaternions_wxyz"][index])
        elif self.poses.coupled:
            poses = self.poses.command(observation)
            for arm in ARMS:
                for key in ("position", "quaternion_wxyz"):
                    result[arm][key] = poses[arm][key]
        return result

    def receipt(self):
        value = self.jaws.receipt()
        value["before_motion"] = {a: copy.deepcopy(self.sequence.arms[a]) for a in sorted(self.before_arms)}
        value["holding_for_jaws"] = self.holding_for_jaws
        value["paired_motion"] = self.poses.receipt()
        value["feedback_boundary"] = self.feedback_boundary
        return value


class MotionContinuity:
    """Continue an unfinished shared path across rounds when the model repeats exactly the same endpoints."""

    def __init__(self):
        self.previous = None
        self.round = 0

    def begin(self, targets, observation):
        schedule = MotionSchedule(targets, observation)
        same = False
        if self.previous is not None and self.previous.poses.coupled:
            old = self.previous.poses
            same = all(
                np.linalg.norm(a[:3, 3] - b[:3, 3]) <= 1e-8
                and Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude() <= 1e-8
                for a, b in zip(old.ends, schedule.poses.ends)
            )
            if same:
                # Keep the original shared path and its tracking state; jaw commands are this round's.
                schedule.poses = old
        schedule.feedback_boundary = dict(
            round=self.round,
            continued_identical_model_endpoints=same,
            interpretation="Execution continuity only; a changed pose goal starts a fresh path. Jaw commands remain "
            "model-chosen each round.",
        )
        self.previous = schedule
        self.round += 1
        return schedule
