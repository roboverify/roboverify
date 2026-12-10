"""Constants of the dual ARX X5 robot in RoboDojo and of the recovery protocol.

The arms are commanded by absolute link6 poses; the simulator converts each per-control pose target into joint
targets with a bounded robot-only inverse kinematics step (see ``env/kinematics.py``).
"""
import numpy as np

ARMS = ("left", "right")
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ACTION_DIM = 14  # left joints 0:6, left jaw 6, right joints 7:13, right jaw 13

LIMIT = 300  # recovery controls per episode
SEGMENT = 10  # controls per model round

# Bounded motion per round: the next target lies within this distance of the measured pose.
ARM_STEP_M = 0.05
ARM_STEP_RAD = 0.35

# Jaw-timing tolerances for "after_pose".
POSITION_TOLERANCE = 0.002
ROTATION_TOLERANCE = 0.02

# Per-control progress of the shared path of a rigid two-arm motion.
PAIR_STEP_M = 0.003
PAIR_STEP_RAD = 0.02

# link6 geometry (RoboDojo Assets/Robots/x5): approach = local +X, finger travel = local +Y. The pad centre lies
# 0.1501 m ahead of link6 along +X; the pad faces span local x 0.1426-0.1576 m and z -0.0104-0.0080 m.
ROBOT_ASSET_SHA256 = "5723a835bf5627a935a8dabb3a44447725bd1465243ce791e221b3e990121d63"
CONTACT_OFFSET = np.array([0.1501, 0.0, 0.0])
PAD_X_RANGE_M = (0.1426, 0.1576)
PAD_Z_RANGE_M = (-0.0104, 0.008)
FULL_OPEN_SEPARATION_M = 0.0888
