"""Geometric check table for the verifier, computed from public measurements without a model call."""
import json
import math

from roboverify.encoding import unpack
from ..robot.arx_x5 import ARMS
from ..robot.arx_x5 import CONTACT_OFFSET as PAD_OFFSET


def _rotate(q, v):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y - w * z) * v[1] + 2 * (x * z + w * y) * v[2],
        2 * (x * y + w * z) * v[0] + (1 - 2 * (x * x + z * z)) * v[1] + 2 * (y * z - w * x) * v[2],
        2 * (x * z - w * y) * v[0] + 2 * (y * z + w * x) * v[1] + (1 - 2 * (x * x + y * y)) * v[2],
    ]


def _pad_centre(position, quaternion):
    r = _rotate(quaternion, tuple(float(x) for x in PAD_OFFSET))
    return [position[i] + r[i] for i in range(3)]


def _r4(v):
    return [round(x, 4) for x in v] if isinstance(v, list) else round(v, 4)


def _decode(text):
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    return unpack(value)


def _points(value, out, source):
    if isinstance(value, dict):
        p = value.get("position")
        if isinstance(p, list) and len(p) == 3 and all(isinstance(x, (int, float)) for x in p):
            out.append(dict(label=str(value.get("label") or value.get("name") or ""), position=p, source=source))
        for k, v in value.items():
            if k != "position":
                _points(v, out, source)
    elif isinstance(value, list):
        for v in value:
            _points(v, out, source)


def measured_points(candidates):
    """All 3-D points reported by the candidates' successful tool calls."""
    out = []
    for c in candidates:
        for e in c.get("evidence") or []:
            if e.get("error"):
                continue
            _points(_decode(e.get("content")), out, dict(candidate=c["candidate"], tool=e.get("name")))
    return out


def _arm_row(arm, target, obs, receipt, pool):
    geometry = obs["public_robot_geometry"]["arms"][arm]
    now = geometry["nominal_contact_position"]
    pad = _pad_centre(target["position"], target["quaternion_wxyz"])
    delta = [pad[i] - now[i] for i in range(3)]
    measured = obs["measured_grippers"][arm]["measured_normalized_opening"]
    command = target["gripper_opening"]
    jaw = "closing" if command < measured - 0.1 else "opening" if command > measured + 0.1 else "hold"
    near = sorted(pool, key=lambda p: math.dist(p["position"], pad))[:3]
    row = dict(
        pad_target=_r4(pad),
        pad_now=_r4(now),
        pad_displacement_m=_r4(math.dist(pad, now)),
        dz_m=_r4(delta[2]),
        jaw=jaw,
        jaw_command=_r4(command),
        jaw_measured=_r4(measured),
        timing=target.get("gripper_timing"),
        nearest_measured_points=[
            dict(
                label=p["label"],
                measured_by_candidate=p["source"]["candidate"],
                tool=p["source"]["tool"],
                distance_m=_r4(math.dist(p["position"], pad)),
            )
            for p in near
        ],
    )
    arms = (receipt or {}).get("arms") or {}
    if isinstance(arms.get(arm), dict) and "requested_rotation_rad" in arms[arm]:
        row["rotation_rad"] = _r4(arms[arm]["requested_rotation_rad"])
    return row


def table(candidates, obs):
    pool = measured_points(candidates)
    rows = []
    for c in candidates:
        targets = (c.get("action") or {}).get("targets")
        if not targets:
            rows.append(dict(candidate_index=c["candidate"], arms=None, note="no parsed action"))
            continue
        evidence = c.get("evidence") or []
        rows.append(
            dict(
                candidate_index=c["candidate"],
                arms={arm: _arm_row(arm, targets[arm], obs, c.get("receipt"), pool) for arm in ARMS},
                tool_calls=len(evidence),
                tool_errors=sum(bool(e.get("error")) for e in evidence),
            )
        )
    return dict(
        meaning="Code-computed from public measured robot geometry and the candidates' own sensor-tool outputs. "
        "pad_target is the commanded nominal pad centre after this segment; nearest_measured_points use "
        "candidate-supplied labels, which are unverified.",
        measured_points_pooled=len(pool),
        candidates=rows,
    )
