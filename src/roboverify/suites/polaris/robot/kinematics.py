"""Franka Panda kinematics for the PolaRiS DROID robot (fixed base, Robotiq 2F-85 on the flange).

Forward kinematics: Franka's published modified-DH parameters (link0 -> flange), then a fixed flange -> grip-site
transform measured on the simulated robot. Inverse kinematics: damped least squares on the 6-D pose error with
joint-limit clamping and a null-space pull toward the starting configuration. Pure numpy.
"""
import numpy as np
from scipy.spatial.transform import Rotation

# Franka Emika Panda, modified DH (Craig): (a_{i-1}, d_i, alpha_{i-1}) per joint; flange d=0.107.
DH = [
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
]
FLANGE_D = 0.107


def _mdh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1.0]])


def link_frames(q):
    """4x4 frames of joints 1..7 (z = joint axis) and the flange, in the robot base (link0) frame."""
    T = np.eye(4)
    frames = []
    for (a, d, al), th in zip(DH, q):
        T = T @ _mdh(a, d, al, th)
        frames.append(T.copy())
    F = T.copy()
    F[:3, 3] = T[:3, 3] + T[:3, 2] * FLANGE_D
    return frames, F


class PandaKinematics:
    def __init__(self, base_T_world, flange_T_site, lower, upper):
        """base_T_world: robot base (link0) pose in world (4x4). flange_T_site: fixed flange -> grip-site transform."""
        self.Tb = np.asarray(base_T_world, float)
        self.Tb_inv = np.linalg.inv(self.Tb)
        self.Ts = np.asarray(flange_T_site, float)
        self.lo = np.asarray(lower, float)
        self.hi = np.asarray(upper, float)

    def fk(self, q):
        """Grip-site pose in world: (position, 3x3 rotation)."""
        _, F = link_frames(q)
        W = self.Tb @ F @ self.Ts
        return W[:3, 3].copy(), W[:3, :3].copy()

    def jacobian(self, q):
        frames, F = link_frames(q)
        site = (F @ self.Ts)[:3, 3]
        J = np.zeros((6, 7))
        for i, T in enumerate(frames):
            z = T[:3, 2]
            p = T[:3, 3]
            J[:3, i] = np.cross(z, site - p)
            J[3:, i] = z
        R = self.Tb[:3, :3]
        return np.vstack([R @ J[:3], R @ J[3:]])

    def ik(self, q0, position, rotation, iters=200, pos_tol=5e-4, rot_tol=2e-3, damping=0.02, null_gain=0.05):
        """Joint configuration reaching the world grip-site pose, starting from q0. Returns (q, receipt)."""
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        qs = q.copy()
        target_p = np.asarray(position, float)
        target_R = np.asarray(rotation, float)
        for k in range(iters):
            p, R = self.fk(q)
            ep = target_p - p
            er = Rotation.from_matrix(target_R @ R.T).as_rotvec()
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                break
            J = self.jacobian(q)
            e = np.r_[ep, er]
            JJt = J @ J.T + damping**2 * np.eye(6)
            Jp = J.T @ np.linalg.solve(JJt, np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (null_gain * (qs - q))
            n = np.max(np.abs(dq))
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo, self.hi)
        p, R = self.fk(q)
        ep = float(np.linalg.norm(target_p - p))
        er = float(np.linalg.norm(Rotation.from_matrix(target_R @ R.T).as_rotvec()))
        return q, dict(
            iterations=k + 1,
            position_error_m=ep,
            rotation_error_rad=er,
            converged=ep < 2e-3 and er < 0.02,
            at_joint_limit=[int(i) for i in np.where((q <= self.lo + 1e-4) | (q >= self.hi - 1e-4))[0]],
        )
