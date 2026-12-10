"""Execution of one round's action over SEGMENT controls.

* Jaw timing: "with_motion" applies the jaw command immediately, "after_pose" once the requested pose is reached,
  "before_motion" holds the starting arm pose until the measured jaw arrives or settles.
* The arm tracks the round's target pose directly (joint-space IK in polaris_robot); there is no base or torso.
"""
import copy

import numpy as np
from scipy.spatial.transform import Rotation

from .polaris_robot import ARMS, POSITION_TOLERANCE, ROTATION_TOLERANCE


def rotation_error(q, cq):
    q = np.asarray(q, float)
    cq = np.asarray(cq, float)
    return float((Rotation.from_quat(q[[1, 2, 3, 0]]) * Rotation.from_quat(cq[[1, 2, 3, 0]]).inv()).magnitude())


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


class MotionSchedule:
    def __init__(self, action, observation):
        targets = copy.deepcopy(action["targets"])
        self.before_arms = {a for a in ARMS if targets[a].get("gripper_timing") == "before_motion"}
        immediate = copy.deepcopy(targets)
        for a in self.before_arms:
            immediate[a]["gripper_timing"] = "with_motion"
        self.jaws = JawSchedule(immediate, observation)
        self.sequence = PreclosureSchedule(targets, observation) if self.before_arms else None
        self.start = copy.deepcopy(observation)
        self.controls = 0
        self.last = None

    @property
    def holding_for_jaws(self):
        if not self.sequence:
            return False
        return any(self.sequence.arms[a]["motion_started_at"] is None for a in self.before_arms)

    def command(self, observation):
        result = self.jaws.command(observation)
        if self.before_arms:
            staged = self.sequence.command(observation)
            for arm in self.before_arms:
                for key in ("position", "quaternion_wxyz"):
                    result[arm][key] = staged[arm][key]
        command = dict(targets=result, arm_mode="track_world_pose")
        self.controls += 1
        self.last = command
        return command

    def receipt(self):
        value = self.jaws.receipt()
        if self.sequence:
            value["before_motion"] = {a: copy.deepcopy(self.sequence.arms[a]) for a in sorted(self.before_arms)}
        else:
            value["before_motion"] = {}
        value["holding_for_jaws"] = self.holding_for_jaws
        return value
