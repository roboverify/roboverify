# Action format

The model returns one JSON object per round:

```json
{"mode": "action", "next_controller": "model", "handoff_goal": null,
 "state": "...", "strategy": "...", "reason": "...",
 "repair_condition": "...", "repair_review": {"status": "unresolved", "evidence": "..."},
 "steps": 10,
 "targets": {"right": {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z],
                       "gripper_opening": 0.0, "gripper_timing": "with_motion"}}}
```

* `targets.right`: absolute gripper-site pose in world metres. The gripper site is the centre between the two
  Robotiq 2F-85 finger pads (contact offset 0). Local +Z is the approach direction, local +X the finger-travel
  direction. The finger tips reach 1.5 cm (open) to 2.9 cm (closed) beyond the site along the approach.
* `gripper_opening`: 0 closed to 1 open; the Robotiq jaw is binary (below 0.5 closes, otherwise opens fully).
* `gripper_timing`: `with_motion` applies the jaw command immediately; `after_pose` once the requested pose is
  reached (2 mm / 0.02 rad); `before_motion` holds the starting arm pose until the measured jaw arrives (within 0.03)
  or settles (three controls without change).

Per-round bounds: 0.05 m and 0.35 rad from the measured pose. Longer translations are clipped to the next 0.05 m
segment and the remainder is reported; requested rotations beyond 0.35 rad are returned to the model as a format
error. The robot has a fixed base: `base_motion` or `torso_delta_m` fields are rejected.

Each round executes 10 controls at 15 Hz. The arm tracks the round's target pose directly: joint-space inverse
kinematics (Franka modified-DH chain plus the measured flange-to-pad-centre transform, damped least squares) gives
seven absolute joint targets, solved once per target and held. The native PolaRiS action is 8-D float32: seven
absolute Panda joint position targets (rad) and the gripper (0 open, 1 close). The execution receipt in the next
observation reports the jaw timing and the IK result (position and rotation error, convergence, joints at limits).

`next_controller` must be `"model"` and `handoff_goal` null: control stays with the model for the whole
episode. `repair_condition` and `repair_review` are the model's own free-text assessment and do not change what is
executed.

A reply that cannot be parsed or validated executes nothing; the parser's message is returned to the model, which
answers again for the same round.
