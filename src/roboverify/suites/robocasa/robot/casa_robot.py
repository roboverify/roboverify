"""Public sensing and native 12-D actions for the RoboCasa PandaOmron.

Observations are RGB-D of the three robot cameras with their calibration and measured robot proprioception
(gripper-site pose, finger joints, base pose, torso height, arm joints and the benchmark's state.* observation).
"""
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

ARMS = ("right",)
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
WIDTH, HEIGHT = 640, 480

LIMIT = 400  # recovery controls per episode
SEGMENT = 10  # controls per model round

# Jaw-timing tolerances for "after_pose".
POSITION_TOLERANCE = 0.002
ROTATION_TOLERANCE = 0.02

# OSC delta scaling: an action component of 1 moves the controller goal by 0.05 m / 0.5 rad.
ARM_POS_SCALE = 0.05
ARM_ROT_SCALE = 0.5

# Bounded motion per round.
ARM_STEP_M = 0.15
ARM_STEP_RAD = 0.35
BASE_STEP_M = 0.15
BASE_STEP_RAD = 0.4
TORSO_STEP_M = 0.1

# The arm reaches its round target by interpolating the controller goal over at most INTERP_MAX_CONTROLS controls.
INTERP_M_PER_CONTROL = 0.025
INTERP_RAD_PER_CONTROL = 0.12
INTERP_MAX_CONTROLS = 7

# Torso joint-position controller: an action component of 1 moves 0.05 m from the measured joint position.
TORSO_ACTION_SCALE = 0.05

# Mobile-base velocity model used to turn a base goal into normalised velocity commands.
BASE_SPEED_M_PER_CONTROL = 0.03
BASE_SPEED_RAD_PER_CONTROL = 0.06
BASE_GAIN_CONTROLS = 3.0

# Panda gripper-site geometry (robosuite panda_gripper.xml): approach = local +Z, finger travel = local +X.
# The finger-pad centres sit 3.6 mm behind the grip site along the approach axis.
PAD_OFFSET = np.array([0.0, 0.0, -0.0036])
APPROACH_LOCAL = np.array([0.0, 0.0, 1.0])
JAW_LOCAL = np.array([1.0, 0.0, 0.0])
FULL_OPEN_SEPARATION = 0.08


def state_digest(raw):
    """Hash of the full MuJoCo state, used to check that a run starts from a known snapshot."""
    state = np.ascontiguousarray(raw.sim.get_state().flatten(), dtype=np.float64)
    return hashlib.sha256(state.tobytes()).hexdigest()


def quat_wxyz(matrix):
    return Rotation.from_matrix(np.asarray(matrix).reshape(3, 3)).as_quat()[[3, 0, 1, 2]]


class CasaRobot:
    def __init__(self, recovery):
        self.recovery = recovery
        self.raw = recovery.env.unwrapped.env
        self.sim = self.raw.sim
        self.robot = self.raw.robots[0]
        model = self.sim.model
        self.site = int(self.robot.eef_site_id["right"])
        parts = self.robot.composite_controller.part_controllers
        self.arm_controller = parts["right"]
        self.base_controller = parts.get("base")
        self.torso_controller = parts.get("torso")
        self.finger_qpos = [int(i) for i in self.robot._ref_gripper_joint_pos_indexes["right"]]
        self.arm_qpos = [int(i) for i in self.robot._ref_joint_pos_indexes]
        # The base controller's own reference site.
        self.base_site = model.site_name2id(self.base_controller.naming_prefix + "center")
        self.torso_qpos = [int(i) for i in self.torso_controller.qpos_index]

    def initial_commanded_opening(self, history_actions):
        last = np.asarray(history_actions[-1]) if len(history_actions) else None
        return 1.0 if last is None else (0.0 if last[6] >= 0.5 else 1.0)

    def eef(self):
        d = self.sim.data
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def base_pose(self):
        d = self.sim.data
        R = d.site_xmat[self.base_site].reshape(3, 3)
        return dict(position=d.site_xpos[self.base_site].tolist(), yaw_rad=float(np.arctan2(R[1, 0], R[0, 0])))

    def numeric(self, commanded_opening):
        d = self.sim.data
        p, R = self.eef()
        fingers = [float(d.qpos[i]) for i in self.finger_qpos]
        separation = abs(fingers[0] - fingers[1]) if len(fingers) == 2 else float(sum(fingers))
        return dict(
            eef_positions=[p.tolist()],
            eef_quaternions_wxyz=[quat_wxyz(R).tolist()],
            measured_grippers={
                "right": dict(
                    measured_joint_positions=fingers,
                    measured_finger_separation_m=separation,
                    measured_normalized_opening=float(np.clip(separation / FULL_OPEN_SEPARATION, 0, 1)),
                    commanded_normalized_opening=float(commanded_opening),
                    command_is_binary_threshold_0p5=True,
                )
            },
            base_pose=self.base_pose(),
            torso_height_m=float(d.qpos[self.torso_qpos[0]]) if self.torso_qpos else 0.0,
            arm_joint_positions=[float(d.qpos[i]) for i in self.arm_qpos],
        )

    def calibration(self, camera):
        from robosuite.utils import camera_utils as CU

        K = CU.get_camera_intrinsic_matrix(self.sim, camera, HEIGHT, WIDTH)
        T = CU.get_camera_extrinsic_matrix(self.sim, camera)
        return dict(
            intrinsic_cv=np.asarray(K).tolist(),
            cam2world_cv=np.asarray(T).tolist(),
            width=WIDTH,
            height=HEIGHT,
            convention="OpenCV pinhole; cam2world_cv maps camera (x right, y down, z forward) to world metres",
        )

    def observe(self, commanded_opening, instruction):
        from robosuite.utils import camera_utils as CU

        value = dict(self.numeric(commanded_opening), instruction=instruction, tool_calibration={})
        for camera in CAMERAS:
            rgb, depth = self.sim.render(camera_name=camera, width=WIDTH, height=HEIGHT, depth=True)
            value[camera] = np.ascontiguousarray(rgb[::-1])
            value[camera + "_depth_m"] = np.ascontiguousarray(
                np.asarray(CU.get_real_depth_map(self.sim, depth[::-1]), np.float32)
            )
            value["tool_calibration"][camera] = self.calibration(camera)
        native = self.recovery.observe()
        value["native_state"] = {k: np.asarray(v).tolist() for k, v in native.items() if k.startswith("state.")}
        return value

    def native_action(self, command):
        """Native 12-D action.

        The arm uses the OSC controller's goal-update mode (action slot 11 = 1): the delta moves the controller goal,
        expressed in the arm base frame, onto the requested pose, so the controller tracks that pose directly.
        """
        a = np.zeros(12)
        c = self.arm_controller
        origin_p = np.asarray(c.origin_pos, float)
        origin_R = np.asarray(c.origin_ori, float).reshape(3, 3)
        if command["arm_mode"] == "track_world_pose":
            target = command["targets"]["right"]
            goal_p = origin_R.T @ (np.asarray(target["position"], float) - origin_p)
            goal_R = (
                origin_R.T @ Rotation.from_quat(np.asarray(target["quaternion_wxyz"], float)[[1, 2, 3, 0]]).as_matrix()
            )
        else:
            goal_p, goal_R = command["hold_base_frame"]
        dp = np.asarray(goal_p) - np.asarray(c.goal_pos, float)
        dr = Rotation.from_matrix(np.asarray(goal_R) @ np.asarray(c.goal_ori, float).reshape(3, 3).T).as_rotvec()
        a[0:3] = np.clip(dp / ARM_POS_SCALE, -1, 1)
        a[3:6] = np.clip(dr / ARM_ROT_SCALE, -1, 1)
        a[6] = 1.0 if float(command["targets"]["right"]["gripper_opening"]) < 0.5 else 0.0
        if command.get("base_goal") is not None:
            a[7:10] = self.base_velocity(command["base_goal"])
        if command.get("torso_goal_m") is not None:
            height = float(self.sim.data.qpos[self.torso_qpos[0]])
            a[10] = np.clip((command["torso_goal_m"] - height) / TORSO_ACTION_SCALE, -1, 1)
        a[11] = 1.0
        return a

    def base_frame_pose(self):
        """Measured gripper-site pose in the arm controller's base frame."""
        c = self.arm_controller
        p, R = self.eef()
        origin_p = np.asarray(c.origin_pos, float)
        origin_R = np.asarray(c.origin_ori, float).reshape(3, 3)
        return origin_R.T @ (p - origin_p), origin_R.T @ R

    def base_velocity(self, goal):
        pose = self.base_pose()
        yaw = pose["yaw_rad"]
        dw = np.asarray(goal["position"][:2]) - np.asarray(pose["position"][:2])
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([c * dw[0] + s * dw[1], -s * dw[0] + c * dw[1]])
        dyaw = (goal["yaw_rad"] - yaw + np.pi) % (2 * np.pi) - np.pi
        return np.clip(
            np.r_[
                local / (BASE_SPEED_M_PER_CONTROL * BASE_GAIN_CONTROLS),
                dyaw / (BASE_SPEED_RAD_PER_CONTROL * BASE_GAIN_CONTROLS),
            ],
            -1,
            1,
        )
