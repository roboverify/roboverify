"""PolaRiS-120 offline tests (no simulator, no model calls)."""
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
from roboverify.suites.polaris.models import verifier
from roboverify.agent import DeepSeekClient
from roboverify.suites.polaris import evaluator
from roboverify.suites.polaris.models.geometry_check import table
from roboverify.suites.polaris.observation import public_observation
from roboverify.suites.polaris.policy import METHODS, PROMPT
from roboverify.suites.polaris.robot import polaris_robot as PR
from roboverify.suites.polaris.robot.action import PARSER_FEEDBACK, compile_action, compile_candidate
from roboverify.suites.polaris.robot.kinematics import PandaKinematics
from roboverify.suites.polaris.robot.motion_schedule import MotionSchedule
from roboverify.suites.polaris.tools import pose, tool_schemas
from roboverify.suites.polaris.tools.grasp_geometry import compile_proposals, encode

K = [[550.0, 0, 320], [0, 550.0, 180], [0, 0, 1]]
LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
Q0 = np.array([0.1865, 0.1069, 0.0837, -2.3744, -0.2643, 2.3173, 0.1727])


def kinematics():
    return PandaKinematics(np.eye(4), PR.MOUNT @ PR._site_offset(), LO, HI)


def make_obs(q=Q0, opening=1.0, commanded=1.0, finger=0.0):
    p, R = kinematics().fk(q)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [np.pi, 0, 0]).as_matrix()
    T[:3, 3] = [0.5, 0.0, 1.0]
    value = dict(
        eef_positions=[p.tolist()],
        eef_quaternions_wxyz=[PR.quat_wxyz(R).tolist()],
        measured_grippers={
            "right": dict(
                measured_joint_positions=[finger],
                measured_finger_separation_m=0.083 * opening,
                closed_limit_reached=False,
                closed_limit_note=None,
                measured_normalized_opening=opening,
                commanded_normalized_opening=commanded,
                command_is_binary_threshold_0p5=True,
            )
        },
        arm_joint_positions=list(q),
        instruction="put the tape into the container",
        tool_calibration={c: dict(intrinsic_cv=K, cam2world_cv=T.tolist(), width=640, height=360) for c in PR.CAMERAS},
        native_state=dict(arm_joint_pos=list(q), gripper_pos=[0.0]),
        original_instruction="put the tape into the container",
        original_task="put the tape into the container",
        tick=130,
        round=0,
        remaining_recovery_controls=300,
        previous_execution_segment=[],
    )
    value["public_robot_geometry"] = pose.execute("robot_grasp_geometry", {}, value, {})
    return value


def make_action(p, q, opening=1.0, timing="with_motion", **extra):
    value = dict(
        mode="action",
        next_controller="model",
        handoff_goal=None,
        state="s",
        strategy="t",
        reason="r",
        repair_condition="c",
        repair_review=dict(status="unresolved", evidence="e"),
        steps=10,
        targets=dict(right=dict(position=list(p), quaternion_wxyz=list(q), gripper_opening=opening, gripper_timing=timing)),
    )
    value.update(extra)
    return json.dumps(value)


def root_state(position, rotation=None, velocity=(0, 0, 0)):
    q = (rotation or Rotation.identity()).as_quat()[[3, 0, 1, 2]]
    return np.r_[position, q, velocity, 0, 0, 0]


class OfflineTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(PR.LIMIT, 300)
        self.assertEqual(PR.SEGMENT, 10)
        self.assertEqual(PR.CAMERAS, ("external_cam", "wrist_cam"))
        self.assertEqual((PR.ARM_STEP_M, PR.ARM_STEP_RAD), (0.05, 0.35))

    def test_site_axes(self):
        M = PR.SITE_IN_BASE_LINK[:3, :3]
        self.assertAlmostEqual(np.linalg.det(M), 1.0, 9)
        np.testing.assert_allclose(M @ PR.APPROACH_LOCAL, [1, 0, 0])
        np.testing.assert_allclose(M @ PR.JAW_LOCAL, [0, 1, 0])

    def test_ik_round_trip(self):
        k = kinematics()
        rng = np.random.default_rng(0)
        converged = 0
        for _ in range(40):
            q = np.clip(Q0 + rng.normal(0, 0.25, 7), LO, HI)
            p, R = k.fk(q)
            qs, receipt = k.ik(Q0, p, R)
            converged += receipt["converged"]
            if receipt["converged"]:
                self.assertLess(np.linalg.norm(k.fk(qs)[0] - p), 2e-3)
        self.assertGreaterEqual(converged, 36)

    def test_segment_bounds_and_fixed_base(self):
        o = make_obs()
        q = o["eef_quaternions_wxyz"][0]
        far = np.asarray(o["eef_positions"][0]) + [0.2, 0, 0]
        a, r = compile_action(make_action(far, q), o)
        moved = np.linalg.norm(np.array(a["targets"]["right"]["position"]) - o["eef_positions"][0])
        self.assertAlmostEqual(moved, 0.05, 9)
        self.assertAlmostEqual(r["arms"]["right"]["remaining_distance_m"], 0.15, 9)
        self.assertEqual(r["method"], "normalize quaternion scale; track model endpoint with next 5cm/0.35rad segment")
        for extra in (dict(base_motion=dict(forward_m=0, left_m=0, yaw_rad=0)), dict(torso_delta_m=0)):
            with self.assertRaises(AssertionError) as error:
                compile_action(make_action(far, q, **extra), o)
            self.assertIn("fixed base", str(error.exception))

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
        for bad in (two_arms, dict(v, steps=9), dict(v, next_controller="pi"), dict(v, mode="observe")):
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
        a, _ = compile_action(make_action(np.asarray(o["eef_positions"][0]) + [0.03, 0, 0], q, 0.0, "after_pose"), o)
        s = MotionSchedule(a, o)
        self.assertEqual(s.command(o)["targets"]["right"]["gripper_opening"], 1.0)
        reached = dict(o, eef_positions=[a["targets"]["right"]["position"]])
        self.assertEqual(s.command(reached)["targets"]["right"]["gripper_opening"], 0.0)

    def test_before_motion_holds_pose(self):
        o = make_obs(opening=1.0)
        q = o["eef_quaternions_wxyz"][0]
        a, _ = compile_action(make_action(np.asarray(o["eef_positions"][0]) + [0.03, 0, 0], q, 0.0, "before_motion"), o)
        s = MotionSchedule(a, o)
        self.assertEqual(s.command(o)["targets"]["right"]["position"], o["eef_positions"][0])
        self.assertTrue(s.holding_for_jaws)
        closed = copy.deepcopy(o)
        closed["measured_grippers"]["right"]["measured_normalized_opening"] = 0.0
        self.assertEqual(s.command(closed)["targets"]["right"]["position"], a["targets"]["right"]["position"])
        self.assertFalse(s.holding_for_jaws)

    def test_tracks_round_target_directly(self):
        o = make_obs()
        a, _ = compile_action(make_action(np.asarray(o["eef_positions"][0]) + [0, 0.04, 0], o["eef_quaternions_wxyz"][0]), o)
        command = MotionSchedule(a, o).command(o)
        self.assertEqual(command["arm_mode"], "track_world_pose")
        self.assertEqual(command["targets"]["right"]["position"], a["targets"]["right"]["position"])
        self.assertEqual(set(command), {"targets", "arm_mode"})

    def test_native_action_ik(self):
        robot = PR.PolarisRobot.__new__(PR.PolarisRobot)
        robot.kin = kinematics()
        robot.goal = robot.q_goal = robot.last_ik = None
        robot.q = lambda: Q0.copy()
        p, R = robot.kin.fk(Q0)
        command = dict(
            targets=dict(right=dict(position=(p + [0.0, 0.05, 0.0]).tolist(), quaternion_wxyz=PR.quat_wxyz(R).tolist(), gripper_opening=0.2)),
            arm_mode="track_world_pose",
        )
        a = robot.native_action(command)
        self.assertEqual((a.shape, a.dtype), ((8,), np.float32))
        self.assertEqual(a[7], 1.0)
        self.assertTrue(robot.last_ik["converged"])
        np.testing.assert_allclose(robot.kin.fk(a[:7].astype(float))[0], p + [0, 0.05, 0], atol=2e-3)
        self.assertTrue(np.array_equal(robot.native_action(command), a))

    def test_pose_from_contact_axes(self):
        o = make_obs()
        args = dict(
            arm="right",
            contact_position=[0.5, 0.0, 0.1],
            orientation_mode="axes",
            approach_direction=[0, 0, -1],
            jaw_direction=[0, 1, 0],
        )
        res = pose.execute("pose_from_contact_axes", args, o, {})
        R = Rotation.from_quat(np.array(res["desired_quaternion_wxyz"])[[1, 2, 3, 0]])
        np.testing.assert_allclose(R.apply([0, 0, 1]), [0, 0, -1], atol=1e-9)
        np.testing.assert_allclose(R.apply([1, 0, 0]), [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(res["desired_position"], [0.5, 0.0, 0.1], atol=1e-12)
        step = np.linalg.norm(np.asarray(res["next_position"]) - o["eef_positions"][0])
        self.assertAlmostEqual(step, min(0.05, res["requested_translation_m"]), 9)

    def test_robot_geometry_fingertip(self):
        o = make_obs(finger=np.pi / 8)
        arm = pose.execute("robot_grasp_geometry", {}, o, {})["arms"]["right"]
        tip = np.linalg.norm(np.asarray(arm["fingertip_tip_position"]) - arm["nominal_contact_position"])
        self.assertAlmostEqual(tip, 0.022, 9)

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
        out = compile_proposals(response, o["tool_calibration"][PR.CAMERAS[0]], "right", o)["candidates"][0]
        world = np.asarray(o["tool_calibration"][PR.CAMERAS[0]]["cam2world_cv"]) @ p
        np.testing.assert_allclose(out["desired_position"], world[:3, 3] + 0.0934 * world[:3, 2], atol=1e-6)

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
        prompt = PROMPT.read_text(encoding="utf-8")
        for required in ["300 executed recovery controls", "15 Hz", "Robotiq 2F-85", "fixed base", "0.05 metres and 0.35 radians"]:
            self.assertIn(required, prompt)
        for absent in ["base_motion", "torso", "RoboCasa"]:
            self.assertNotIn(absent, prompt)
        self.assertNotIn(b"\r", PROMPT.read_bytes())

    def test_public_boundary(self):
        o = make_obs()
        sensors = {
            k: o[k]
            for k in (
                "eef_positions",
                "eef_quaternions_wxyz",
                "measured_grippers",
                "arm_joint_positions",
                "native_state",
                "tool_calibration",
                "instruction",
            )
        }
        for c in PR.CAMERAS:
            sensors[c] = np.zeros((360, 640, 3), np.uint8)
            sensors[c + "_depth_m"] = np.ones((360, 640), np.float32)
        public_observation(sensors, dict(instruction=o["instruction"]))
        for extra in (dict(base_pose={}), dict(object_pose=[0, 0, 0])):
            with self.assertRaises(AssertionError):
                public_observation(dict(sensors, **extra), dict(instruction=o["instruction"]))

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
                dict(type="text", text="pre_failure_tick_000120_external_cam"),
                dict(type="localImage", path=str(png)),
                dict(type="text", text="ACTUAL EXECUTION OUTCOME AND CURRENT OBSERVATION:\n" + json.dumps(o)),
                dict(type="text", text="recovery_tick_000130_wrist_cam"),
                dict(type="localImage", path=str(png)),
            ]
            self.assertEqual(len(content(inputs)), len(inputs))
            a, r = compile_action(make_action(np.asarray(o["eef_positions"][0]) + [0.02, 0, 0], o["eef_quaternions_wxyz"][0]), o)
            candidates = [dict(candidate=i, raw_text="x", action=a, receipt=r, evidence=[]) for i in range(5)]
            body = verifier.build(inputs, [], inputs, candidates, o, None)
            self.assertEqual(body["messages"][0]["content"], verifier.PROMPT)
            self.assertIn("task success holds", verifier.PROMPT)
            row = table(candidates, o)["candidates"][0]["arms"]["right"]
            np.testing.assert_allclose(row["pad_target"], np.round(a["targets"]["right"]["position"], 4))
            record = json.loads(verifier.round_record(0, o, candidates[0], None)["text"].split("\n", 1)[1])
            self.assertEqual(record["decision_state"]["jaw_at_closed_limit_empty_or_thin_part"], {"right": False})
            self.assertEqual(
                verifier.parse('{"selected_index": 2, "subgoal": "a", "stage": "b"}', {2})["selected_index"], 2
            )

    def test_single_and_roboverify_get_the_same_input(self):
        o = make_obs()
        reply = make_action(np.asarray(o["eef_positions"][0]) + [0.02, 0, 0], o["eef_quaternions_wxyz"][0])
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

    def test_package_judge(self):
        """cases.json is read from the package, runtime/ and the root go on sys.path, and the scorer feeds the
        package judge the current state (judge.Judge(task), judge.state_from_env(env, judge.objects))."""
        judge_src = "\n".join(
            [
                "class Judge:",
                "    def __init__(self, task):",
                "        self.task, self.objects, self.states = task, ['cup', 'board'], []",
                "    def update(self, state):",
                "        self.states.append(state)",
                "        return state['ok'], dict(task=self.task, calls=len(self.states))",
                "def state_from_env(env, names):",
                "    return dict(ok=env['ok'], objects=list(names))",
                "",
            ]
        )
        case = dict(id="DROID-MoveLatteCup-layout-000", task="DROID-MoveLatteCup", judge=dict(rule="on_top"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runtime").mkdir()
            (root / "cases.json").write_text(json.dumps([case]))
            (root / "judge.py").write_text(judge_src)
            saved_path, saved_env = list(sys.path), os.environ.get("POLARIS120_DIR")
            os.environ["POLARIS120_DIR"] = str(root)
            sys.modules.pop("judge", None)
            try:
                cases, sha = evaluator.load_benchmark()
                self.assertEqual(cases, [case])
                self.assertEqual(len(sha), 64)
                self.assertEqual(sys.path[:2], [str(root), str(root / "runtime")])
                env = dict(ok=False)
                scorer = evaluator.make_scorer(env, case)
                self.assertEqual(scorer(), (False, dict(task="DROID-MoveLatteCup", calls=1)))
                env["ok"] = True
                self.assertEqual(scorer(), (True, dict(task="DROID-MoveLatteCup", calls=2)))
            finally:
                sys.path[:] = saved_path
                sys.modules.pop("judge", None)
                if saved_env is None:
                    os.environ.pop("POLARIS120_DIR")
                else:
                    os.environ["POLARIS120_DIR"] = saved_env


if __name__ == "__main__":
    unittest.main(verbosity=2)
