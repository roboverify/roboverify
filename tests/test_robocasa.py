"""RoboCasa-180 offline tests (no simulator, no model calls)."""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from roboverify.encoding import content, pack, unpack
from roboverify import deepseek_api
from roboverify.suites.robocasa.models import verifier
from roboverify.agent import DeepSeekClient
from roboverify.suites.robocasa import evaluator
from roboverify.suites.robocasa.models.geometry_check import table
from roboverify.suites.robocasa.observation import public_observation
from roboverify.suites.robocasa.policy import METHODS, PROMPT
from roboverify.suites.robocasa.robot.action import PARSER_FEEDBACK, compile_action, compile_candidate
from roboverify.suites.robocasa.robot.casa_robot import CAMERAS, LIMIT, PAD_OFFSET, SEGMENT, CasaRobot, quat_wxyz
from roboverify.suites.robocasa.robot.motion_schedule import MotionSchedule
from roboverify.suites.robocasa.tools import pose, tool_schemas
from roboverify.suites.robocasa.tools.grasp_geometry import compile_proposals, encode

K = [[415.7, 0, 320], [0, 415.7, 240], [0, 0, 1]]


def make_obs(p=(0.5, -0.6, 1.1), opening=1.0, commanded=1.0):
    q = quat_wxyz(Rotation.from_euler("xyz", [np.pi, 0, 0]).as_matrix()).tolist()
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [np.pi, 0, 0]).as_matrix()
    T[:3, 3] = [0.5, -0.6, 2.0]
    value = dict(
        eef_positions=[list(p)],
        eef_quaternions_wxyz=[q],
        measured_grippers={
            "right": dict(
                measured_joint_positions=[0.04 * opening, -0.04 * opening],
                measured_finger_separation_m=0.08 * opening,
                measured_normalized_opening=opening,
                commanded_normalized_opening=commanded,
                command_is_binary_threshold_0p5=True,
            )
        },
        base_pose=dict(position=[0.5, -0.8, 0.7], yaw_rad=np.pi / 2),
        torso_height_m=0.1,
        arm_joint_positions=[0] * 7,
        tool_calibration={c: dict(intrinsic_cv=K, cam2world_cv=T.tolist(), width=640, height=480) for c in CAMERAS},
        native_state={"state.gripper_qpos": [0.04, -0.04]},
        instruction="Open the left drawer.",
        original_instruction="Open the left drawer.",
        original_task="Open the left drawer.",
        tick=350,
        round=0,
        remaining_recovery_controls=400,
        previous_execution_segment=[],
    )
    value["public_robot_geometry"] = pose.execute("robot_grasp_geometry", {}, value, {})
    return value


def make_action(p, q, opening=1.0, timing="with_motion", base=None, torso=0):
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
            targets=dict(
                right=dict(position=list(p), quaternion_wxyz=list(q), gripper_opening=opening, gripper_timing=timing)
            ),
            base_motion=base or dict(forward_m=0, left_m=0, yaw_rad=0),
            torso_delta_m=torso,
        )
    )


class FakeController:
    def __init__(self):
        self.origin_pos = np.array([0.5, -0.8, 0.7])
        self.origin_ori = Rotation.from_euler("z", np.pi / 2).as_matrix()
        self.goal_pos = np.array([0.1, 0.0, 0.4])
        self.goal_ori = np.eye(3)


class OfflineTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(LIMIT, 400)
        self.assertEqual(SEGMENT, 10)
        self.assertEqual(CAMERAS, ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"))

    def test_segment_bounds_and_mobile(self):
        o = make_obs()
        q = o["eef_quaternions_wxyz"][0]
        a, r = compile_action(
            make_action([0.9, -0.6, 1.1], q, base=dict(forward_m=0.5, left_m=0, yaw_rad=0), torso=0.3), o
        )
        moved = np.linalg.norm(np.array(a["targets"]["right"]["position"]) - o["eef_positions"][0])
        self.assertAlmostEqual(moved, 0.15, 6)
        self.assertAlmostEqual(a["base_motion"]["forward_m"], 0.15, 9)
        self.assertAlmostEqual(a["torso_delta_m"], 0.1, 9)
        self.assertAlmostEqual(r["base"]["remaining_translation_m"], 0.35, 6)

    def test_rotation_feedback(self):
        o = make_obs()
        q = Rotation.from_rotvec([0, 0, 0.8]) * Rotation.from_quat(np.array(o["eef_quaternions_wxyz"][0])[[1, 2, 3, 0]])
        with self.assertRaises(AssertionError):
            compile_candidate(make_action(o["eef_positions"][0], q.as_quat()[[3, 0, 1, 2]].tolist()), o)

    def test_schema_rejections(self):
        o = make_obs()
        v = json.loads(make_action(o["eef_positions"][0], o["eef_quaternions_wxyz"][0]))
        two_arms = copy.deepcopy(v)
        two_arms["targets"]["left"] = two_arms["targets"]["right"]
        bad_base = dict(v, base_motion={"forward_m": 1})
        for bad in (two_arms, bad_base, dict(v, steps=9), dict(v, next_controller="pi")):
            with self.assertRaises(AssertionError):
                compile_action(json.dumps(bad), o)

    def test_action_inside_text(self):
        o = make_obs()
        text = make_action(o["eef_positions"][0], o["eef_quaternions_wxyz"][0])
        a, _ = compile_action("Plan first.\n```json\n" + text + "\n```", o)
        self.assertEqual(a["targets"]["right"]["position"], o["eef_positions"][0])

    def test_after_pose_jaw(self):
        o = make_obs(commanded=1.0)
        q = o["eef_quaternions_wxyz"][0]
        a, _ = compile_action(make_action([0.52, -0.6, 1.1], q, opening=0.0, timing="after_pose"), o)
        s = MotionSchedule(a, o)
        self.assertEqual(s.command(o)["targets"]["right"]["gripper_opening"], 1.0)
        reached = copy.deepcopy(o)
        reached["eef_positions"] = [a["targets"]["right"]["position"]]
        self.assertEqual(s.command(reached)["targets"]["right"]["gripper_opening"], 0.0)

    def test_before_motion_holds_pose(self):
        o = make_obs(opening=1.0)
        q = o["eef_quaternions_wxyz"][0]
        a, _ = compile_action(make_action([0.52, -0.6, 1.1], q, opening=0.0, timing="before_motion"), o)
        s = MotionSchedule(a, o)
        self.assertEqual(s.command(o)["targets"]["right"]["position"], o["eef_positions"][0])
        self.assertTrue(s.holding_for_jaws)
        closed = copy.deepcopy(o)
        closed["measured_grippers"]["right"]["measured_normalized_opening"] = 0.0
        self.assertNotEqual(s.command(closed)["targets"]["right"]["position"], o["eef_positions"][0])

    def test_interpolation_reaches_target(self):
        o = make_obs()
        q = o["eef_quaternions_wxyz"][0]
        a, _ = compile_action(make_action([0.6, -0.6, 1.1], q), o)
        s = MotionSchedule(a, o)
        positions = [s.command(o)["targets"]["right"]["position"] for _ in range(SEGMENT)]
        np.testing.assert_allclose(positions[0], [0.525, -0.6, 1.1], atol=1e-9)
        np.testing.assert_allclose(positions[-1], a["targets"]["right"]["position"], atol=1e-9)

    def test_base_round_holds_arm(self):
        o = make_obs()
        a, _ = compile_action(
            make_action(
                o["eef_positions"][0], o["eef_quaternions_wxyz"][0], base=dict(forward_m=0.1, left_m=0, yaw_rad=0)
            ),
            o,
        )
        c = MotionSchedule(a, o).command(o)
        self.assertEqual(c["arm_mode"], "hold_relative_to_base")
        self.assertAlmostEqual(c["base_goal"]["position"][1], -0.7, 9)  # forward along a +90 deg heading is world +y

    def test_native_action_goal_update(self):
        robot = CasaRobot.__new__(CasaRobot)
        robot.arm_controller = c = FakeController()
        target = c.origin_pos + c.origin_ori @ np.array([0.12, 0.01, 0.41])
        goal_R = c.origin_ori @ Rotation.from_euler("z", 0.2).as_matrix()
        command = dict(
            targets=dict(
                right=dict(position=target.tolist(), quaternion_wxyz=quat_wxyz(goal_R).tolist(), gripper_opening=0.2)
            ),
            arm_mode="track_world_pose",
            base_goal=None,
            torso_goal_m=None,
        )
        a = robot.native_action(command)
        np.testing.assert_allclose(a[0:3] * 0.05, [0.02, 0.01, 0.01], atol=1e-9)
        np.testing.assert_allclose(a[3:6] * 0.5, [0, 0, 0.2], atol=1e-9)
        self.assertEqual(a[6], 1.0)
        self.assertEqual(a[11], 1.0)

    def test_pose_from_contact_axes(self):
        o = make_obs()
        args = dict(
            arm="right",
            contact_position=[0.6, -0.6, 0.9],
            orientation_mode="axes",
            approach_direction=[0, 0, -1],
            jaw_direction=[0, 1, 0],
        )
        res = pose.execute("pose_from_contact_axes", args, o, {})
        R = Rotation.from_quat(np.array(res["desired_quaternion_wxyz"])[[1, 2, 3, 0]])
        np.testing.assert_allclose(R.apply([0, 0, 1]), [0, 0, -1], atol=1e-9)
        np.testing.assert_allclose(R.apply([1, 0, 0]), [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(np.array(res["desired_position"]) + R.apply(PAD_OFFSET), [0.6, -0.6, 0.9], atol=1e-9)

    def test_contact_graspnet_conversion(self):
        o = make_obs()
        p = np.eye(4)
        p[:3, :3] = Rotation.from_euler("xyz", [0.0, 0.0, 0.3]).as_matrix()
        p[:3, 3] = [0.0, 0.0, 0.9]
        response = dict(
            schema="ora.model-service.grasp-proposals.v1",
            poses_camera_npy_base64=encode(p[None]),
            scores_npy_base64=encode(np.array([0.9])),
            openings_m_npy_base64=encode(np.array([0.04])),
            model="m",
        )
        out = compile_proposals(response, o["tool_calibration"][CAMERAS[0]], "right", o)["candidates"][0]
        world = np.asarray(o["tool_calibration"][CAMERAS[0]]["cam2world_cv"]) @ p
        np.testing.assert_allclose(out["desired_position"], world[:3, 3] + 0.097 * world[:3, 2], atol=1e-6)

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
                "propose_point_grasps",
            ],
        )
        self.assertEqual(METHODS, {"roboverify": 5, "single": 1})
        prompt = PROMPT.read_text()
        for required in ['"base_motion"', "torso_delta_m", "400 executed recovery controls", "Franka Panda"]:
            self.assertIn(required, prompt)

    def test_public_boundary(self):
        o = make_obs()
        sensors = {
            k: o[k]
            for k in (
                "eef_positions",
                "eef_quaternions_wxyz",
                "measured_grippers",
                "base_pose",
                "torso_height_m",
                "arm_joint_positions",
                "native_state",
                "tool_calibration",
                "instruction",
            )
        }
        for c in CAMERAS:
            sensors[c] = np.zeros((480, 640, 3), np.uint8)
            sensors[c + "_depth_m"] = np.ones((480, 640), np.float32)
        public_observation(sensors, dict(instruction=o["instruction"]))
        with self.assertRaises(AssertionError):
            public_observation(dict(sensors, object_pose=[0, 0, 0]), dict(instruction=o["instruction"]))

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
                dict(type="text", text="pre_failure_tick_000340_robot0_agentview_left"),
                dict(type="localImage", path=str(png)),
                dict(type="text", text="ACTUAL EXECUTION OUTCOME AND CURRENT OBSERVATION:\n" + json.dumps(o)),
                dict(type="text", text="recovery_tick_000350_robot0_eye_in_hand"),
                dict(type="localImage", path=str(png)),
            ]
            self.assertEqual(len(content(inputs)), len(inputs))
            a, r = compile_action(make_action([0.52, -0.6, 1.1], o["eef_quaternions_wxyz"][0]), o)
            candidates = [dict(candidate=i, raw_text="x", action=a, receipt=r, evidence=[]) for i in range(5)]
            body = verifier.build(inputs, [], inputs, candidates, o, None)
            self.assertEqual(body["messages"][0]["content"], verifier.PROMPT)
            self.assertIn("right", table(candidates, o)["candidates"][0]["arms"])
            self.assertEqual(
                verifier.parse('{"selected_index": 2, "subgoal": "a", "stage": "b"}', {2})["selected_index"], 2
            )

    def test_single_and_roboverify_get_the_same_input(self):
        o = make_obs()
        reply = make_action([0.52, -0.6, 1.1], o["eef_quaternions_wxyz"][0])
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
            self.assertEqual(requests[1][-1]["content"][0]["text"], "OBS 1")
            self.assertTrue(requests[5][-1]["content"][0]["text"].startswith("ROUND CONTEXT:"))
        finally:
            deepseek_api.chat = original

    def test_load_benchmark_reads_cases_json(self):
        case = dict(id="CloseFridge-101000", intervention=500, instruction="Close the fridge doors.", budget=400)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cases.json").write_text(json.dumps([case]))
            (root / "benchmark.py").write_text("class Recovery:\n    pass\n")
            saved_path, saved_env = list(sys.path), os.environ.get("ROBOCASA180_DIR")
            os.environ["ROBOCASA180_DIR"] = str(root)
            sys.modules.pop("benchmark", None)
            try:
                Recovery, cases, sha = evaluator.load_benchmark()
                self.assertEqual(Recovery.__module__, "benchmark")
                self.assertEqual(cases, [case])
                self.assertEqual(len(sha), 64)
            finally:
                sys.path[:] = saved_path
                sys.modules.pop("benchmark", None)
                if saved_env is None:
                    os.environ.pop("ROBOCASA180_DIR")
                else:
                    os.environ["ROBOCASA180_DIR"] = saved_env


if __name__ == "__main__":
    unittest.main(verbosity=2)
