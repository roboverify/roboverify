"""Observation fields passed to the model: robot sensors, the task instruction and the policy's own history."""

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")

SENSOR_FIELDS = {
    "states",
    "eef_positions",
    "eef_quaternions_wxyz",
    "instruction",
    "remaining_steps",
    "tool_calibration",
    "measured_grippers",
}


def public_observation(obs, history):
    """Check one robot observation and attach the original instruction."""
    assert obs["instruction"] == history["instruction"], "Original instruction must remain exact"
    allowed = SENSOR_FIELDS | {c + s for c in CAMERAS for s in ("", "_depth_m")}
    assert set(obs) <= allowed, "Unexpected observation fields: " + str(set(obs) - allowed)
    return dict(obs, original_instruction=history["instruction"])
