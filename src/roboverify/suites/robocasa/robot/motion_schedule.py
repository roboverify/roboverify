"""Execution of one round's action over SEGMENT controls.

* Jaw timing: "with_motion" applies the jaw command immediately, "after_pose" once the requested pose is reached,
  "before_motion" holds the starting arm pose until the measured jaw arrives or settles.
* The arm interpolates its controller goal from the start pose to the round target.
* While a non-zero base_motion executes, the arm keeps its pose relative to the base and only the jaw command applies.
"""
import copy

import numpy as np
from scipy.spatial.transform import Rotation

from .casa_robot import (
    ARMS,
    INTERP_M_PER_CONTROL,
    INTERP_MAX_CONTROLS,
    INTERP_RAD_PER_CONTROL,
    POSITION_TOLERANCE,
    ROTATION_TOLERANCE,
)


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

        base = action.get("base_motion") or {}
        self.base_motion = dict(
            forward_m=float(base.get("forward_m", 0)),
            left_m=float(base.get("left_m", 0)),
            yaw_rad=float(base.get("yaw_rad", 0)),
        )
        self.base_active = any(abs(v) > 1e-9 for v in self.base_motion.values())
        start = observation["base_pose"]
        yaw = float(start["yaw_rad"])
        c, s = np.cos(yaw), np.sin(yaw)
        f, l = self.base_motion["forward_m"], self.base_motion["left_m"]
        self.base_goal = dict(
            position=[start["position"][0] + c * f - s * l, start["position"][1] + s * f + c * l, start["position"][2]],
            yaw_rad=yaw + self.base_motion["yaw_rad"],
        )
        self.torso_delta = float(action.get("torso_delta_m", 0) or 0)
        self.torso_goal = float(observation["torso_height_m"]) + self.torso_delta
        self.start = copy.deepcopy(observation)
        self.controls = 0
        self.last = None

        self.interp = {}
        for i, arm in enumerate(ARMS):
            p0 = np.asarray(observation["eef_positions"][i], float)
            q0 = np.asarray(observation["eef_quaternions_wxyz"][i], float)
            p1 = np.asarray(targets[arm]["position"], float)
            q1 = np.asarray(targets[arm]["quaternion_wxyz"], float)
            n = max(
                1,
                int(np.ceil(np.linalg.norm(p1 - p0) / INTERP_M_PER_CONTROL)),
                int(np.ceil(rotation_error(q1, q0) / INTERP_RAD_PER_CONTROL)),
            )
            self.interp[arm] = dict(p0=p0, q0=q0, controls=min(INTERP_MAX_CONTROLS, n))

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
        if not self.base_active:
            for arm in ARMS:
                k0 = 0
                if arm in self.before_arms:
                    k0 = self.sequence.arms[arm]["motion_started_at"]
                    if k0 is None:
                        continue
                it = self.interp[arm]
                alpha = min(1.0, (self.controls - k0 + 1) / it["controls"])
                if alpha >= 1.0:
                    continue
                p1 = np.asarray(result[arm]["position"], float)
                q1 = np.asarray(result[arm]["quaternion_wxyz"], float)
                r0 = Rotation.from_quat(it["q0"][[1, 2, 3, 0]])
                rv = (Rotation.from_quat(q1[[1, 2, 3, 0]]) * r0.inv()).as_rotvec()
                result[arm]["position"] = (it["p0"] + alpha * (p1 - it["p0"])).tolist()
                result[arm]["quaternion_wxyz"] = (
                    (Rotation.from_rotvec(alpha * rv) * r0).as_quat()[[3, 0, 1, 2]].tolist()
                )
        command = dict(
            targets=result,
            arm_mode="hold_relative_to_base" if self.base_active else "track_world_pose",
            base_goal=self.base_goal if self.base_active else None,
            torso_goal_m=self.torso_goal if abs(self.torso_delta) > 1e-9 else None,
        )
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
        if self.base_active:
            value["base"] = dict(requested=self.base_motion, goal=self.base_goal, arm_held_relative_to_base=True)
        else:
            value["base"] = None
        if abs(self.torso_delta) > 1e-9:
            value["torso"] = dict(requested_delta_m=self.torso_delta, goal_m=self.torso_goal)
        else:
            value["torso"] = None
        return value
