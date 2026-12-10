"""Public sensing and native 8-D actions for the PolaRiS DROID robot (fixed-base Franka Panda, Robotiq 2F-85).

Observations are the two package cameras (external_cam, wrist_cam) as the package composites them (Gaussian-splat
background with ray-traced robot and objects), physical depth (distance_to_image_plane) with calibration, and measured
robot proprioception (grip-site pose, Robotiq finger joint, arm joints and the benchmark's policy observation).
Rendering never advances physics. Images and depth are 640x360 (2x downsampling of the native 1280x720; intrinsics
scaled accordingly).

Grip site: the Robotiq 2F-85 finger-pad centre, PAD_DEPTH_M along the approach from the gripper base_link; local +Z =
approach (= base_link +X), local +X = jaw / finger travel (= base_link +Y). Arm commands: the native 8-D action
(7 absolute Panda joint targets + gripper 0 open / 1 close) from joint-space IK (kinematics.py, Franka DH plus the
measured flange mount); the native joint controller tracks the IK solution directly.
"""
import hashlib
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import PandaKinematics

ARMS = ("right",)
CAMERAS = ("external_cam", "wrist_cam")
WIDTH, HEIGHT = 640, 360
NATIVE_WIDTH, NATIVE_HEIGHT = 1280, 720

LIMIT = 300  # recovery controls per episode (15 Hz)
SEGMENT = 10  # controls per model round

# Jaw-timing tolerances for "after_pose".
POSITION_TOLERANCE = 0.002
ROTATION_TOLERANCE = 0.02

# Bounded arm motion per round.
ARM_STEP_M = 0.05
ARM_STEP_RAD = 0.35

# Flange (panda_link8) -> Robotiq base_link: rotation [[0,0,1],[0,-1,0],[1,0,0]], +0.0182 m along the flange z.
MOUNT = np.array([[0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0.0182], [0, 0, 0, 1.0]])
# The fingertip pad centre lies 0.131 m (open) to 0.145 m (closed) along the approach from base_link; a typical
# partial closure on a 4-6 cm object puts it near 0.135 m.
PAD_DEPTH_M = 0.135
SITE_IN_BASE_LINK = np.eye(4)
SITE_IN_BASE_LINK[:3, :3] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]])
PAD_OFFSET = np.zeros(3)  # the grip site is the contact (pad) centre
APPROACH_LOCAL = np.array([0.0, 0.0, 1.0])
JAW_LOCAL = np.array([1.0, 0.0, 0.0])
FULL_OPEN_SEPARATION = 0.083  # inner pad faces at +-0.0414 m when open
FINGER_CLOSED = math.pi / 4
SEPARATION_PER_RAD = 0.083 / (math.pi / 4)  # approx. linear: each inner finger moves 0.0416 m inward at pi/4
# The finger joint also reaches its closed limit when the pads pinch a thin part, so no separation is reported there.
CLOSED_LIMIT_TOL = 0.02
CLOSED_LIMIT_NOTE = (
    "finger joint at its closed limit: the Robotiq linkage reads the same whether the jaw is empty or pinching a thin "
    "part (rim, wall, handle, edge), so this reading neither confirms nor rules out a retained object"
)
# Fingertip tips beyond the grip site along the approach.
FINGERTIP_BEYOND_SITE_M = {"open": 0.015, "closed": 0.029}
GEOMETRY_SOURCE = (
    "PolaRiS DROID Robotiq 2F-85 (nvidia_droid USD): flange mount and fingertip pad boxes measured in the live runtime"
    "; approach = gripper base_link +X, jaw = base_link +Y; site = pad centre"
)


def _site_offset():
    S = SITE_IN_BASE_LINK.copy()
    S[:3, 3] = [PAD_DEPTH_M, 0, 0]
    return S


def _T(pos, quat_wxyz):
    M = np.eye(4)
    M[:3, 3] = pos
    M[:3, :3] = Rotation.from_quat(np.asarray(quat_wxyz, float)[[1, 2, 3, 0]]).as_matrix()
    return M


def quat_wxyz(matrix):
    return Rotation.from_matrix(np.asarray(matrix).reshape(3, 3)).as_quat()[[3, 0, 1, 2]]


def to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def state_digest(env):
    """Digest of the physical state (robot joints and every rigid object's root state)."""
    h = hashlib.sha256()
    r = env.scene["robot"].data
    for a in (r.joint_pos[0], r.joint_vel[0], r.root_state_w[0]):
        h.update(np.ascontiguousarray(to_numpy(a), np.float64).tobytes())
    for n in sorted(env.scene.rigid_objects):
        h.update(n.encode())
        h.update(np.ascontiguousarray(to_numpy(env.scene[n].data.root_state_w[0]), np.float64).tobytes())
    return h.hexdigest()


def downsample(img):
    """640x360 RGB from a native 1280x720 (RGB or RGBA) frame."""
    import cv2

    return np.ascontiguousarray(cv2.resize(np.asarray(img)[:, :, :3], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))


def video_frame(images):
    return np.concatenate([downsample(images[c]) for c in CAMERAS], axis=1)


class PolarisRobot:
    def __init__(self, env, images):
        """``images``: the latest composited camera frames (updated after every control)."""
        self.env = env
        self.images = images
        self.robot = env.scene["robot"]
        d = self.robot.data
        names = list(d.joint_names)
        self.arm = [names.index(f"panda_joint{i}") for i in range(1, 8)]
        self.fj = names.index("finger_joint")
        self.bodies = list(d.body_names)
        lim = to_numpy(d.soft_joint_pos_limits[0])[self.arm]
        base = self.body("panda_link0")
        self.kin = PandaKinematics(base, MOUNT @ _site_offset(), lim[:, 0], lim[:, 1])
        self.goal = None
        self.q_goal = None
        self.last_ik = None

    def body(self, name):
        d = self.robot.data
        i = self.bodies.index(name)
        return _T(to_numpy(d.body_pos_w[0, i]), to_numpy(d.body_quat_w[0, i]))

    def q(self):
        return to_numpy(self.robot.data.joint_pos[0])[self.arm].astype(float)

    def finger(self):
        return float(to_numpy(self.robot.data.joint_pos[0])[self.fj])

    def initial_commanded_opening(self, history_actions):
        last = np.asarray(history_actions[-1]) if len(history_actions) else None
        return 1.0 if last is None else (0.0 if last[7] >= 0.5 else 1.0)

    def eef(self):
        W = self.body("base_link") @ _site_offset()
        return W[:3, 3].copy(), W[:3, :3].copy()

    def history_row(self):
        """The benchmark's native policy observation (arm joints, normalized gripper 0 open to 1 closed)."""
        return dict(arm_joint_pos=self.q().tolist(), gripper_pos=[float(np.clip(self.finger() / FINGER_CLOSED, 0, 1))])

    def numeric(self, commanded_opening):
        p, R = self.eef()
        f = self.finger()
        closed = bool(f >= FINGER_CLOSED - CLOSED_LIMIT_TOL)
        separation = (
            None
            if closed
            else float(np.clip(FULL_OPEN_SEPARATION - SEPARATION_PER_RAD * max(f, 0.0), 0, FULL_OPEN_SEPARATION))
        )
        return dict(
            eef_positions=[p.tolist()],
            eef_quaternions_wxyz=[quat_wxyz(R).tolist()],
            measured_grippers={
                "right": dict(
                    measured_joint_positions=[f],
                    measured_finger_separation_m=separation,
                    closed_limit_reached=closed,
                    closed_limit_note=CLOSED_LIMIT_NOTE if closed else None,
                    measured_normalized_opening=float(np.clip(1 - f / FINGER_CLOSED, 0, 1)),
                    commanded_normalized_opening=float(commanded_opening),
                    command_is_binary_threshold_0p5=True,
                )
            },
            arm_joint_positions=self.q().tolist(),
        )

    def calibration(self, camera):
        cam = self.env.scene[camera].data
        K = to_numpy(cam.intrinsic_matrices[0]).astype(float).copy()
        K[:2] *= WIDTH / NATIVE_WIDTH
        T = _T(to_numpy(cam.pos_w[0]), to_numpy(cam.quat_w_ros[0]))
        return dict(
            intrinsic_cv=K.tolist(),
            cam2world_cv=T.tolist(),
            width=WIDTH,
            height=HEIGHT,
            convention="OpenCV pinhole; cam2world_cv maps camera (x right, y down, z forward) to world metres",
        )

    def observe(self, commanded_opening, instruction):
        value = dict(self.numeric(commanded_opening), instruction=instruction, tool_calibration={})
        for camera in CAMERAS:
            value[camera] = downsample(self.images[camera])
            depth = to_numpy(self.env.scene[camera].data.output["distance_to_image_plane"][0]).reshape(
                NATIVE_HEIGHT, NATIVE_WIDTH
            )
            value[camera + "_depth_m"] = np.ascontiguousarray(depth[::2, ::2].astype(np.float32))
            value["tool_calibration"][camera] = self.calibration(camera)
        value["native_state"] = self.history_row()
        return value

    def native_action(self, command):
        """Native 8-D action: IK joint targets for the commanded grip-site pose, plus the binary jaw.

        IK is solved when the commanded pose changes (seeded with the previous solution, retried from the measured
        joints if it does not converge); the joint targets are then held until the next change.
        """
        target = command["targets"]["right"]
        p = np.asarray(target["position"], float)
        R = Rotation.from_quat(np.asarray(target["quaternion_wxyz"], float)[[1, 2, 3, 0]]).as_matrix()
        qm = self.q()
        changed = (
            self.goal is None
            or np.linalg.norm(p - self.goal[0]) > 1e-6
            or np.linalg.norm(Rotation.from_matrix(R @ self.goal[1].T).as_rotvec()) > 1e-6
        )
        if changed:
            seed = self.q_goal if self.q_goal is not None else qm
            qs, receipt = self.kin.ik(seed, p, R)
            if not receipt["converged"]:
                q2, r2 = self.kin.ik(qm, p, R)
                if (
                    r2["position_error_m"] + 0.1 * r2["rotation_error_rad"]
                    < receipt["position_error_m"] + 0.1 * receipt["rotation_error_rad"]
                ):
                    qs, receipt = q2, r2
            self.goal = (p, R)
            self.q_goal = qs
            self.last_ik = dict(receipt, requested_position=p.tolist())
        cmd = np.clip(self.q_goal, self.kin.lo, self.kin.hi)
        grip = 1.0 if float(target["gripper_opening"]) < 0.5 else 0.0
        return np.r_[cmd, grip].astype(np.float32)
