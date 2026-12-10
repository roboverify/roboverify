"""Parse a model's action JSON, bound it to the next segment and validate its schema.

The action keeps the model's direction, requested endpoint and jaw command; it is only clipped to the per-round
motion bounds. Validation error messages are returned to the model verbatim.
"""
import json
import math
import re

import numpy as np
from scipy.spatial.transform import Rotation

from .casa_robot import ARM_STEP_M, ARM_STEP_RAD, ARMS, BASE_STEP_M, BASE_STEP_RAD, TORSO_STEP_M

ROTATION_FEEDBACK = (
    "Requested rotation exceeds the published 0.35-radian segment; return the next segment for your same intended plan."
)
PARSER_FEEDBACK = (
    "No action executed. The existing action parser reports: {error}. Return one complete action JSON for this "
    "same candidate using the supplied schema and current measured poses."
)


def parse(text):
    """Extract exactly one action object from the model's reply."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        if len(blocks) == 1:
            return json.loads(blocks[0])
        if blocks:
            raise ValueError("Ambiguous multiple JSON blocks")
        # Accept an explanatory prefix followed by one complete action object.
        decoder = json.JSONDecoder()
        objects = []
        index = 0
        while index < len(text):
            at = text.find("{", index)
            if at < 0:
                break
            try:
                value, end = decoder.raw_decode(text, at)
            except json.JSONDecodeError:
                index = at + 1
                continue
            if isinstance(value, dict) and "mode" in value and "targets" in value:
                objects.append(value)
            index = end
        if len(objects) != 1:
            raise ValueError("Exactly one complete action JSON object required")
        return objects[0]


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _rotation(q):
    return Rotation.from_quat(np.asarray(q, dtype=float)[[1, 2, 3, 0]])


def _strip_type(raw):
    value = dict(raw)
    if "type" in value:
        assert value["type"] == "json_object" or value["type"] == value.get("mode"), "Unknown metadata"
        value.pop("type")
    return value


def _validate_motion(value, observation):
    assert isinstance(value, dict), "JSON action object required"
    assert set(value) in (
        {"steps", "reason", "targets"},
        {"steps", "reason", "targets", "type"},
    ), "Action fields required"
    assert "type" not in value or value["type"] == "json_object", "Unknown metadata"
    assert type(value["steps"]) is int and value["steps"] == 10, "Exactly 10 controls required"
    assert isinstance(value["reason"], str) and value["reason"].strip(), "Visible-evidence reason required"
    assert isinstance(value["targets"], dict) and set(value["targets"]) == set(
        ARMS
    ), 'targets requires exactly the arm "right"'
    for i, arm in enumerate(ARMS):
        target = value["targets"][arm]
        assert set(target) == {"position", "quaternion_wxyz", "gripper_closed"}, "Exact target schema required"
        assert type(target["gripper_closed"]) is bool
        for key, size in [("position", 3), ("quaternion_wxyz", 4)]:
            values = target[key]
            assert isinstance(values, list) and len(values) == size
            assert all(type(x) in (int, float) and math.isfinite(x) for x in values)
        assert abs(np.linalg.norm(target["quaternion_wxyz"]) - 1) <= 0.0001, "Nonunit quaternion"
        distance = np.linalg.norm(np.array(target["position"]) - observation["eef_positions"][i])
        assert distance <= ARM_STEP_M + 1e-8, "Translation exceeds 0.15m"
        angle = (
            _rotation(target["quaternion_wxyz"]) * _rotation(observation["eef_quaternions_wxyz"][i]).inv()
        ).magnitude()
        assert angle <= ARM_STEP_RAD + 1e-8, "Rotation exceeds .35rad"


def validate(text, observation):
    """Validate the full action schema; returns the action with derived ``gripper_closed`` flags."""
    value = json.loads(text)
    projected = json.loads(json.dumps(value))
    for arm in ARMS:
        target = projected["targets"][arm]
        timing = target.pop("gripper_timing", "with_motion")
        assert timing in ["with_motion", "after_pose", "before_motion"]
        opening = target.pop("gripper_opening")
        assert type(opening) in (int, float) and math.isfinite(opening) and 0 <= opening <= 1
        target["gripper_closed"] = opening < 0.5

    v = _strip_type(projected)
    assert v["mode"] == "action"
    for k in ["state", "strategy", "reason", "repair_condition"]:
        assert isinstance(v[k], str) and v[k].strip(), k
    review = v["repair_review"]
    assert review["status"] in ("repaired", "unresolved", "uncertain")
    assert isinstance(review["evidence"], str) and review["evidence"].strip()
    _validate_motion({k: v[k] for k in ["steps", "reason", "targets"]}, observation)

    for arm in ARMS:
        value["targets"][arm]["gripper_closed"] = value["targets"][arm]["gripper_opening"] < 0.5

    assert value.get("next_controller") == "model", "next_controller must be model"
    assert value.get("handoff_goal") is None, "handoff_goal must be null"
    return value


def _compile_mobile(value, receipt):
    base = value.get("base_motion")
    if base is None:
        base = dict(forward_m=0, left_m=0, yaw_rad=0)
    assert isinstance(base, dict) and set(base) == {
        "forward_m",
        "left_m",
        "yaw_rad",
    }, "base_motion requires exactly forward_m, left_m and yaw_rad"
    assert all(_finite(base[k]) for k in base), "base_motion values must be finite numbers"
    torso = value.get("torso_delta_m", 0)
    assert _finite(torso), "torso_delta_m must be a finite number"
    planar = float(np.hypot(base["forward_m"], base["left_m"]))
    yaw = float(base["yaw_rad"])
    scale = min(1.0, BASE_STEP_M / max(planar, 1e-12), BASE_STEP_RAD / max(abs(yaw), 1e-12))
    segment = dict(
        forward_m=float(base["forward_m"]) * scale, left_m=float(base["left_m"]) * scale, yaw_rad=yaw * scale
    )
    torso_segment = float(np.clip(torso, -TORSO_STEP_M, TORSO_STEP_M))
    receipt["base"] = dict(
        requested=dict(base),
        segment=segment,
        remaining_translation_m=planar * (1 - scale),
        remaining_yaw_rad=abs(yaw) * (1 - scale),
        arm_target_applies=planar <= 1e-9 and abs(yaw) <= 1e-9,
    )
    receipt["torso"] = dict(
        requested_delta_m=float(torso), segment_delta_m=torso_segment, remaining_m=abs(float(torso) - torso_segment)
    )
    value["base_motion"] = segment
    value["torso_delta_m"] = torso_segment


def compile_action(text, observation):
    """Return (bounded action, receipt) for the model reply ``text``."""
    original = parse(text)
    value = json.loads(json.dumps(original))
    receipt = dict(original_proposal=original, arms={})
    for i, arm in enumerate(ARMS):
        target = value["targets"][arm]
        q = np.asarray(target["quaternion_wxyz"], float)
        p = np.asarray(target["position"], float)
        assert p.shape == (3,) and q.shape == (4,) and np.isfinite(np.r_[p, q]).all() and np.linalg.norm(q) > 1e-8
        norm = float(np.linalg.norm(q))
        q = q / norm
        current = np.asarray(observation["eef_positions"][i], float)
        cq = np.asarray(observation["eef_quaternions_wxyz"][i], float)
        cr = Rotation.from_quat(cq[[1, 2, 3, 0]])
        goal = Rotation.from_quat(q[[1, 2, 3, 0]])
        rv = (goal * cr.inv()).as_rotvec()
        angle = float(np.linalg.norm(rv))
        nr = Rotation.from_rotvec(rv * min(1.0, ARM_STEP_RAD / max(angle, 1e-12))) * cr
        delta = p - current
        distance = float(np.linalg.norm(delta))
        target["position"] = (current + delta * min(1.0, ARM_STEP_M / max(distance, 1e-12))).tolist()
        target["quaternion_wxyz"] = nr.as_quat()[[3, 0, 1, 2]].tolist()
        receipt["arms"][arm] = dict(
            requested_position=p.tolist(),
            requested_quaternion_norm=norm,
            requested_translation_m=distance,
            requested_rotation_rad=angle,
            segment_position=target["position"],
            segment_quaternion_wxyz=target["quaternion_wxyz"],
            remaining_distance_m=max(0.0, distance - ARM_STEP_M),
            gripper_opening=target["gripper_opening"],
        )
    _compile_mobile(value, receipt)
    compiled = validate(json.dumps(value), observation)
    receipt.update(
        method="normalize quaternion scale; track model endpoint with next 0.15m/0.35rad segment (interpolated "
        "within the round); base/torso next bounded segment",
        object_dependent_recovery_policy=False,
        original_raw_response_preserved=True,
    )
    return compiled, receipt


def compile_candidate(text, observation):
    """compile_action plus the per-round rotation bound the model is told about."""
    action, receipt = compile_action(text, observation)
    assert not any(r["requested_rotation_rad"] > 0.351 for r in receipt["arms"].values()), ROTATION_FEEDBACK
    return action, receipt
