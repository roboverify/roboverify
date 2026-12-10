# Action format

The model returns one JSON object per round:

```json
{"mode": "action", "next_controller": "model", "handoff_goal": null,
 "state": "...", "strategy": "...", "reason": "...",
 "repair_condition": "...", "repair_review": {"status": "unresolved", "evidence": "..."},
 "steps": 10,
 "targets": {"right": {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z],
                       "gripper_opening": 0.0, "gripper_timing": "with_motion"}},
 "base_motion": {"forward_m": 0, "left_m": 0, "yaw_rad": 0}, "torso_delta_m": 0}
```

* `targets.right`: absolute gripper-site pose in world metres. Gripper-site local +Z is the approach direction and
  local +X the finger-travel direction; the finger-pad centre is 3.6 mm behind the site along +Z.
* `gripper_opening`: 0 closed to 1 open; the Panda jaw is binary (below 0.5 closes fully).
* `gripper_timing`: `with_motion` applies the jaw command immediately; `after_pose` once the requested pose is
  reached; `before_motion` holds the starting arm pose until the measured jaw arrives or settles.
* `base_motion`: forward/left/yaw in the current base heading frame; while it is non-zero the arm keeps its pose
  relative to the base and only the jaw command applies.
* `torso_delta_m`: raises or lowers the torso lift.

Per-round bounds: arm 0.15 m / 0.35 rad (requests beyond 0.35 rad are returned to the model as a format error;
longer translations are clipped and the remainder is reported), base 0.15 m / 0.4 rad, torso 0.1 m.

`next_controller` must be `"model"` and `handoff_goal` null: control stays with the model for the whole
episode. `repair_condition` and `repair_review` are the model's own free-text assessment and do not change what is
executed.

A reply that cannot be parsed or validated executes nothing; the parser's message is returned to the model, which
answers again for the same round.
