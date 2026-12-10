"""RoboDojo-220 offline tests (no simulator, no model calls)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from roboverify.encoding import content, pack, unpack
from roboverify.suites.robodojo.env.session import compare_evidence
from roboverify import deepseek_api
from roboverify.suites.robodojo.models import verifier
from roboverify.agent import DeepSeekClient
from roboverify.suites.robodojo.models.geometry_check import table
from roboverify.suites.robodojo.observation import public_observation
from roboverify.suites.robodojo.policy import METHODS, PROMPT
from roboverify.suites.robodojo.robot.action import PARSER_FEEDBACK, compile_action, compile_candidate
from roboverify.suites.robodojo.robot.arx_x5 import ARMS, CAMERAS, CONTACT_OFFSET, LIMIT, SEGMENT
from roboverify.suites.robodojo.robot.motion_schedule import MotionContinuity, MotionSchedule
from roboverify.suites.robodojo.tools import coordination, pose, tool_schemas
from roboverify.suites.robodojo.tools.grasp_geometry import compile_proposals, encode

K = [[320.0, 0, 320], [0, 320.0, 240], [0, 0, 1]]
DOWN = Rotation.from_euler("y", np.pi / 2)  # link6 +X (approach) pointing down
POSITIONS = ([0.0, 0.2, 0.9], [0.0, -0.2, 0.9])


def make_obs(opening=1.0, commanded=1.0):
    q = DOWN.as_quat()[[3, 0, 1, 2]].tolist()
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [np.pi, 0, 0]).as_matrix()
    T[:3, 3] = [0.3, 0.0, 1.6]
    grippers = {
        arm: dict(
            measured_joint_positions=[0.044 * opening, 0.044 * opening],
            measured_normalized_opening=opening,
            commanded_normalized_opening=commanded,
        )
        for arm in ARMS
    }
    value = dict(
        states=[0.0] * 14,
        eef_positions=[list(p) for p in POSITIONS],
        eef_quaternions_wxyz=[q, q],
        measured_grippers=grippers,
        remaining_steps=600,
        tool_calibration={c: dict(intrinsic_cv=K, cam2world_cv=T.tolist(), width=640, height=480) for c in CAMERAS},
        instruction="Stack the blocks.",
        original_instruction="Stack the blocks.",
        original_task="Stack the blocks.",
        tick=120,
        round=0,
        remaining_recovery_controls=LIMIT,
        previous_execution_segment=[],
    )
    value["public_robot_geometry"] = pose.execute("robot_grasp_geometry", {}, value, {})
    return value


def make_action(targets, opening=1.0, timing="with_motion"):
    return json.dumps(
        dict(
            mode="action",
            next_controller="model",
            handoff_goal=None,
            state="s",
            strategy="t",
            reason="r",
            repair_condition="c",
            repair_review=dict(status="unresolved", evidence="e"),
            steps=10,
            targets={
                arm: dict(position=list(p), quaternion_wxyz=list(q), gripper_opening=opening, gripper_timing=timing)
                for arm, (p, q) in zip(ARMS, targets)
            },
        )
    )


def hold(o, **changes):
    targets = [(o["eef_positions"][i], o["eef_quaternions_wxyz"][i]) for i in range(2)]
    for i, p in changes.items():
        targets[int(i)] = (p, targets[int(i)][1])
    return targets


class OfflineTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(LIMIT, 300)
        self.assertEqual(SEGMENT, 10)
        self.assertEqual(ARMS, ("left", "right"))
        self.assertEqual(CAMERAS, ("cam_high", "cam_left_wrist", "cam_right_wrist"))

    def test_segment_bounds(self):
        o = make_obs()
        a, r = compile_action(make_action(hold(o, **{"0": [0.4, 0.2, 0.9]})), o)
        moved = np.linalg.norm(np.array(a["targets"]["left"]["position"]) - o["eef_positions"][0])
        self.assertAlmostEqual(moved, 0.05, 9)
        self.assertAlmostEqual(r["arms"]["left"]["remaining_distance_m"], 0.35, 9)
        self.assertEqual(a["targets"]["right"]["position"], o["eef_positions"][1])
        self.assertIn("5cm/0.35rad", r["method"])

    def test_rotation_feedback(self):
        o = make_obs()
        q = (Rotation.from_rotvec([0, 0, 0.8]) * DOWN).as_quat()[[3, 0, 1, 2]].tolist()
        targets = hold(o)
        targets[0] = (targets[0][0], q)
        with self.assertRaises(AssertionError):
            compile_candidate(make_action(targets), o)

    def test_schema_rejections(self):
        o = make_obs()
        v = json.loads(make_action(hold(o)))
        one_arm = copy.deepcopy(v)
        del one_arm["targets"]["left"]
        for bad in (one_arm, dict(v, steps=9), dict(v, next_controller="pi")):
            with self.assertRaises((AssertionError, KeyError)):
                compile_action(json.dumps(bad), o)

    def test_action_inside_text(self):
        o = make_obs()
        a, _ = compile_action("Plan first.\n```json\n" + make_action(hold(o)) + "\n```", o)
        self.assertEqual(a["targets"]["left"]["position"], o["eef_positions"][0])

    def test_after_pose_jaw(self):
        o = make_obs(commanded=1.0)
        a, _ = compile_action(make_action(hold(o, **{"0": [0.02, 0.2, 0.9]}), opening=0.0, timing="after_pose"), o)
        s = MotionSchedule(a["targets"], o)
        first = s.command(o)
        self.assertEqual(first["left"]["gripper_opening"], 1.0)
        self.assertFalse(first["left"]["gripper_closed"])
        reached = copy.deepcopy(o)
        reached["eef_positions"] = [a["targets"][arm]["position"] for arm in ARMS]
        self.assertEqual(s.command(reached)["left"]["gripper_opening"], 0.0)

    def test_before_motion_holds_pose(self):
        o = make_obs(opening=1.0)
        a, _ = compile_action(make_action(hold(o, **{"0": [0.02, 0.2, 0.9]}), opening=0.0, timing="before_motion"), o)
        s = MotionSchedule(a["targets"], o)
        self.assertEqual(s.command(o)["left"]["position"], o["eef_positions"][0])
        self.assertTrue(s.holding_for_jaws)
        closed = copy.deepcopy(o)
        for arm in ARMS:
            closed["measured_grippers"][arm]["measured_normalized_opening"] = 0.0
        self.assertEqual(s.command(closed)["left"]["position"], a["targets"]["left"]["position"])

    def test_direct_tracking(self):
        o = make_obs()
        a, _ = compile_action(make_action(hold(o, **{"0": [0.03, 0.2, 0.9]})), o)
        s = MotionSchedule(a["targets"], o)
        self.assertFalse(s.poses.coupled)
        for _ in range(SEGMENT):
            np.testing.assert_allclose(s.command(o)["left"]["position"], [0.03, 0.2, 0.9], atol=1e-12)
        receipt = s.receipt()
        self.assertEqual(receipt["controls"], SEGMENT)
        self.assertFalse(receipt["paired_motion"]["coupled"])

    def test_rigid_pair_path(self):
        o = make_obs()
        pair = coordination.execute(
            dict(
                translation_world_m=[0, 0, 0.1],
                pivot_world_m=[0, 0, 0.9],
                rotation_axis_world=[0, 0, 1],
                rotation_rad=0,
            ),
            o,
        )
        self.assertAlmostEqual(pair["common_progress_fraction"], 0.5, 9)
        targets = [(pair["next_targets"][arm]["position"], pair["next_targets"][arm]["quaternion_wxyz"]) for arm in ARMS]
        a, _ = compile_action(make_action(targets), o)
        continuity = MotionContinuity()
        s = continuity.begin(a["targets"], o)
        self.assertTrue(s.poses.coupled)
        first = s.command(o)
        np.testing.assert_allclose(first["left"]["position"], [0.0, 0.2, 0.903], atol=1e-9)
        # The same endpoints in the next round continue the shared path.
        self.assertIs(continuity.begin(a["targets"], o).poses, s.poses)

    def test_pose_from_contact_axes(self):
        o = make_obs()
        args = dict(
            arm="right",
            contact_position=[0.1, -0.2, 0.75],
            orientation_mode="axes",
            approach_direction=[0, 0, -1],
            jaw_direction=[0, 1, 0],
        )
        res = pose.execute("pose_from_contact_axes", args, o, {})
        R = Rotation.from_quat(np.array(res["desired_quaternion_wxyz"])[[1, 2, 3, 0]])
        np.testing.assert_allclose(R.apply([1, 0, 0]), [0, 0, -1], atol=1e-9)
        np.testing.assert_allclose(R.apply([0, 1, 0]), [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(
            np.array(res["desired_position"]) + R.apply(CONTACT_OFFSET), [0.1, -0.2, 0.75], atol=1e-9
        )
        step = np.linalg.norm(np.array(res["next_position"]) - o["eef_positions"][1])
        self.assertAlmostEqual(step, min(0.05, res["requested_translation_m"]), 9)

    def test_contact_graspnet_conversion(self):
        o = make_obs()
        p = np.eye(4)
        p[:3, :3] = Rotation.from_euler("xyz", [0.0, 0.0, 0.3]).as_matrix()
        p[:3, 3] = [0.0, 0.0, 0.7]
        response = dict(
            schema="ora.model-service.grasp-proposals.v1",
            poses_camera_npy_base64=encode(p[None]),
            scores_npy_base64=encode(np.array([0.9])),
            openings_m_npy_base64=encode(np.array([0.04])),
            model="m",
        )
        out = compile_proposals(response, o["tool_calibration"][CAMERAS[0]], "left", o)["candidates"][0]
        world = np.asarray(o["tool_calibration"][CAMERAS[0]]["cam2world_cv"]) @ p
        np.testing.assert_allclose(out["desired_position"], world[:3, 3] - 0.0467 * world[:3, 2], atol=1e-6)

    def test_tools_and_prompts(self):
        names = [t["function"]["name"] for t in tool_schemas()]
        self.assertEqual(
            names,
            [
                "measure_pixels",
                "vector_between",
                "pose_from_contact_axes",
                "robot_grasp_geometry",
                "read_execution_history",
                "propose_grasps",
                "rigid_pair_target",
                "propose_point_grasps",
            ],
        )
        self.assertIn("(5cm/0.35rad per arm)", tool_schemas()[6]["function"]["description"])
        self.assertEqual(METHODS, {"roboverify": 5, "single": 1})
        prompt = PROMPT.read_text()
        self.assertNotIn("\r", prompt)
        for required in ["within 0.05 metres and 0.35 radians", "Maximum 300 recovery controls", "ROUND CONTEXT", '"left"']:
            self.assertIn(required, prompt)

    def test_public_boundary(self):
        o = make_obs()
        keys = ("states", "eef_positions", "eef_quaternions_wxyz", "measured_grippers", "remaining_steps")
        sensors = {k: o[k] for k in keys + ("tool_calibration", "instruction")}
        for c in CAMERAS:
            sensors[c] = np.zeros((480, 640, 3), np.uint8)
            sensors[c + "_depth_m"] = np.ones((480, 640), np.float32)
        public_observation(sensors, dict(instruction=o["instruction"]))
        with self.assertRaises(AssertionError):
            public_observation(dict(sensors, object_pose=[0, 0, 0]), dict(instruction=o["instruction"]))

    def test_replay_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, c = (Path(d) / f"{n}.npz" for n in "abc")
            np.savez(a, **{"scene/x": np.array([0.1, 0.2]), "native/success": np.array([0])})
            np.savez(b, **{"scene/x": np.array([0.1005, 0.2]), "native/success": np.array([0])})
            np.savez(c, **{"scene/x": np.array([0.1, 0.2]), "native/success": np.array([1])})
            self.assertTrue(compare_evidence(a, b)["passed"])
            self.assertFalse(compare_evidence(a, c)["passed"])

    def test_lossless_encoding(self):
        shared = {"long": "x" * 200}
        value = dict(a=[shared] * 10, b=shared)
        packed = pack(value)
        self.assertNotEqual(packed, value)
        self.assertEqual(unpack(packed), value)

    def test_verifier_request(self):
        o = make_obs()
        with tempfile.TemporaryDirectory() as d:
            png = Path(d) / "x.png"
            Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(png)
            inputs = [
                dict(type="text", text="COMPACT FACTUAL HISTORY:\n" + json.dumps([dict(tick=0, numeric={})])),
                dict(type="text", text="pre_failure_tick_000110_cam_high"),
                dict(type="localImage", path=str(png)),
                dict(type="text", text="ACTUAL EXECUTION OUTCOME AND CURRENT OBSERVATION:\n" + json.dumps(o)),
                dict(type="text", text="recovery_tick_000120_cam_left_wrist"),
                dict(type="localImage", path=str(png)),
            ]
            self.assertEqual(len(content(inputs)), len(inputs))
            a, r = compile_action(make_action(hold(o, **{"0": [0.02, 0.2, 0.9]})), o)
            candidates = [dict(candidate=i, raw_text="x", action=a, receipt=r, evidence=[]) for i in range(5)]
            body = verifier.build(inputs, [], inputs, candidates, o, None)
            self.assertEqual(body["messages"][0]["content"], verifier.PROMPT)
            self.assertEqual(set(table(candidates, o)["candidates"][0]["arms"]), set(ARMS))
            self.assertEqual(
                verifier.parse('{"selected_index": 2, "subgoal": "a", "stage": "b"}', {2})["selected_index"], 2
            )

    def test_single_and_roboverify_get_the_same_input(self):
        o = make_obs()
        reply = make_action(hold(o, **{"0": [0.02, 0.2, 0.9]}))
        seen = {}
        original = deepseek_api.chat

        def fake_chat(body, folder, cache_dir):
            key = "verifier" if "verifier" in str(folder) else "generation"
            seen.setdefault(key, []).append(copy.deepcopy(body))
            if key == "verifier":
                text = '{"subgoal": "a", "stage": "b", "per_candidate": [], "selected_index": 0, "reason": "r"}'
            else:
                text = reply
            return dict(choices=[dict(message=dict(role="assistant", content=text), finish_reason="stop")]), 0.0

        deepseek_api.chat = fake_chat
        try:
            requests = {}
            for samples in (1, 5):
                seen.clear()
                with tempfile.TemporaryDirectory() as d:
                    client = DeepSeekClient(
                        Path(d), PROMPT.read_text(), tool_schemas(), None, lambda: o, samples,
                        compile_candidate, PARSER_FEEDBACK, verifier,
                    )
                    for r in range(2):
                        head = [dict(type="text", text="COMPACT FACTUAL HISTORY:\n[]")] if r == 0 else []
                        client.turn(head + [dict(type="text", text="OBS " + str(r))], r, "case")
                requests[samples] = seen["generation"][-1]["messages"]
                self.assertEqual(len(seen["generation"]), 2 * samples)
                self.assertEqual("verifier" in seen, samples > 1)
            self.assertEqual(requests[1][0], requests[5][0])
            self.assertEqual(requests[1][0]["content"], PROMPT.read_text())
            single, verified = requests[1][-1]["content"][0]["text"], requests[5][-1]["content"][0]["text"]
            self.assertEqual(single, "OBS 1")
            self.assertTrue(verified.startswith("ROUND CONTEXT:"))
        finally:
            deepseek_api.chat = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
