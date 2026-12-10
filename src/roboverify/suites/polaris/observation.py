"""Observation fields passed to the model: robot sensors, the task instruction and the policy's own history."""

CAMERAS = ("external_cam", "wrist_cam")

SENSOR_FIELDS = {
    "eef_positions",
    "eef_quaternions_wxyz",
    "instruction",
    "tool_calibration",
    "measured_grippers",
    "arm_joint_positions",
    "native_state",
}


def public_observation(obs, history):
    """Check one robot observation and attach the original instruction."""
    assert obs["instruction"] == history["instruction"], "Original instruction must remain exact"
    allowed = SENSOR_FIELDS | {c + s for c in CAMERAS for s in ("", "_depth_m")}
    assert set(obs) <= allowed, "Unexpected observation fields: " + str(set(obs) - allowed)
    return dict(obs, original_instruction=history["instruction"])
