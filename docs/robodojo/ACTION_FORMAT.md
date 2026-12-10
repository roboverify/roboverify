# Action format

The model returns one JSON object per round:

```json
{"mode": "action", "next_controller": "model", "handoff_goal": null,
 "state": "...", "strategy": "...", "reason": "...",
 "repair_condition": "...", "repair_review": {"status": "unresolved", "evidence": "..."},
 "steps": 10,
 "targets": {"left":  {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z],
                       "gripper_opening": 1.0, "gripper_timing": "with_motion"},
             "right": {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z],
                       "gripper_opening": 0.0, "gripper_timing": "after_pose"}}}
```

* `targets.<arm>`: absolute link6 pose in environment metres. link6 local +X is the approach direction and local +Y
  the finger-travel direction; the nominal pad centre is 0.1501 m ahead of link6 along +X.
* `gripper_opening`: continuous, 0 closed to 1 open.
* `gripper_timing`: `with_motion` applies the jaw command immediately; `after_pose` once the requested pose is
  reached (2 mm / 0.02 rad); `before_motion` holds the starting arm pose until the measured jaw opening arrives
  (within 0.03) or settles (three consecutive controls changing by less than 0.005).

Per-round bounds: each arm 0.05 m / 0.35 rad from its measured pose. Requests beyond 0.35 rad are returned to the
model as a format error; longer translations are clipped to the next 5 cm segment and the remainder is reported. The
round has 10 controls, and in each control both arms track their round target directly; the simulator converts the
target into joint targets with one bounded inverse-kinematics step (at most 2 cm / 0.1 rad in task space and 0.05 rad
per joint). When both targets are the same rigid motion of both current poses (see the `rigid_pair_target` tool), the
arms follow one shared path (3 mm / 0.02 rad of progress per control) and advance only while both track it within
2 mm / 0.01 rad; if the next round repeats the same endpoints, the unfinished path continues.

`next_controller` must be `"model"` and `handoff_goal` null: control stays with the model for the whole
episode. `repair_condition` and `repair_review` are the model's own free-text assessment and do not change what is
executed.

A reply that cannot be parsed or validated executes nothing; the parser's message is returned to the model, which
answers again for the same round.
