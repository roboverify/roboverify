"""Observation fields passed to the model: robot sensors, the task instruction and the policy's own history."""

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")

SENSOR_FIELDS = {
    "eef_positions",
    "eef_quaternions_wxyz",
    "instruction",
    "tool_calibration",
    "measured_grippers",
    "base_pose",
    "torso_height_m",
    "arm_joint_positions",
    "native_state",
}


def public_observation(obs, history):
    """Check one robot observation and attach the original instruction."""
    assert obs["instruction"] == history["instruction"]
    allowed = SENSOR_FIELDS | {c + s for c in CAMERAS for s in ("", "_depth_m")}
    assert set(obs) <= allowed, "Unexpected observation fields: " + str(set(obs) - allowed)
    return dict(obs, original_instruction=history["instruction"])
