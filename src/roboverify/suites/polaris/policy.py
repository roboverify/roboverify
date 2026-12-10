"""Recovery policy: builds each round's model input, answers tool calls and turns the chosen action into controls."""
import base64
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from roboverify import grasp
from roboverify.config import grasp_service_dir
from roboverify.files import plain, write_json
from .robot.action import compile_candidate
from .robot.motion_schedule import MotionSchedule
from .robot.polaris_robot import CAMERAS, LIMIT, SEGMENT, PolarisRobot
from .tools import learned_grasps, point_grasps, pose, tool_schemas

PROMPT = Path(__file__).resolve().parent / "prompts" / "generation.txt"
METHODS = {"roboverify": 5, "single": 1}
WORKER_STARTUP_S = 600


class Policy:
    def __init__(self, method, samples=None, dry_run=False):
        assert method in METHODS, f"Unknown method {method}"
        self.method = method
        self.samples = samples or METHODS[method]
        assert (self.samples > 1) == (method == "roboverify")
        self.instructions = PROMPT.read_text(encoding="utf-8")
        self.dry_run = dry_run
        self.client = None
        self.worker = None
        self.worker_log = None
        self.round = 0
        self.feedback = []
        self.identity = dict(method=method, samples=self.samples)

    def bind(self, env, tick, output, history, images):
        """``images``: the composited camera frames of the restored entry state."""
        self.robot = PolarisRobot(env, images)
        self.branch = tick
        self.tick = tick
        self.output = Path(output)
        self.case_id = self.output.name
        self.root = self.output / "model"
        self.root.mkdir()
        self.instruction = history["instruction"]
        self.commanded_opening = self.robot.initial_commanded_opening(history["actions"])
        if not self.dry_run:
            self._start_grasp_worker()

    def _start_grasp_worker(self):
        """Start the Contact-GraspNet worker for this episode."""
        service = grasp_service_dir()
        self.mailbox = self.root / "grasp-service"
        self.mailbox.mkdir()
        python = service / "env" / "bin" / "python"
        worker = Path(grasp.__file__).resolve().parent / "worker.py"
        self.worker_log = (self.mailbox / "worker.log").open("w")
        self.worker = subprocess.Popen(
            [
                str(python if python.exists() else sys.executable),
                "-u",
                str(worker),
                "--service-dir",
                str(service),
                "--mailbox",
                str(self.mailbox),
            ],
            stdout=self.worker_log,
            stderr=subprocess.STDOUT,
        )
        start = time.monotonic()
        while not (self.mailbox / "worker-health.json").exists():
            assert self.worker.poll() is None, "Grasp worker failed to start; see worker.log"
            if time.monotonic() - start > WORKER_STARTUP_S:
                raise TimeoutError("Grasp worker startup")
            time.sleep(1)
        assert json.loads((self.mailbox / "worker-health.json").read_text()).get("ready"), "Grasp worker not ready"

    def observe(self):
        """Public sensors only: RGB-D of the two cameras, their calibration and robot proprioception."""
        return self.robot.observe(self.commanded_opening, self.instruction)

    def tool(self, name, args):
        if name == "read_execution_history":
            lo, hi, stride = [args[k] for k in ["start_tick", "end_tick", "stride"]]
            assert all(type(x) is int for x in (lo, hi, stride)) and 0 <= lo <= hi <= self.tick and stride >= 1
            rows = [r for r in self.history["states"] if lo <= r["tick"] <= hi and (r["tick"] - lo) % stride == 0]
            last = min(hi, len(self.history["actions"]) - 1)
            actions = [dict(tick=i, action=self.history["actions"][i]) for i in range(lo, last + 1, stride)]
            result = plain(
                dict(
                    observations=rows,
                    actions=actions,
                    semantics="Native 8-D actions are commands (7 absolute joint targets, gripper 0 open / 1 close); "
                    "measured robot state fields are observations. No future frames or actions.",
                )
            )
        elif name == "propose_grasps":
            result = learned_grasps.execute(args, self.obs, self.depths, self.directory, self.mailbox)
        elif name == "propose_point_grasps":
            result = point_grasps.execute(args, self.obs, self.depths, self.directory)
        else:
            result = pose.execute(name, args, self.obs, self.depths)
        with (self.directory / "tools.jsonl").open("a") as f:
            f.write(json.dumps(plain(dict(name=name, arguments=args, result=result))) + "\n")
        blocks = [dict(type="inputText", text=json.dumps(plain(result)))]
        if result.get("preview_image_path"):
            preview = (self.directory / result["preview_image_path"]).resolve()
            assert preview.is_relative_to(self.directory.resolve())
            data = base64.b64encode(preview.read_bytes()).decode()
            blocks.append(dict(type="inputImage", imageUrl="data:image/png;base64," + data))
        return blocks

    def _new_client(self):
        from roboverify.agent import DeepSeekClient

        from .models import verifier
        from .robot.action import PARSER_FEEDBACK

        (self.root / "instructions.txt").write_text(self.instructions, encoding="utf-8")
        return DeepSeekClient(
            self.root / "candidates",
            self.instructions,
            tool_schemas(),
            self.tool,
            lambda: self.obs,
            samples=self.samples,
            compile_candidate=compile_candidate,
            parser_feedback=PARSER_FEEDBACK,
            verifier=verifier,
            file_cache=self.output / "file-cache",
            dry_run=self.dry_run,
        )

    def _first_round_inputs(self, history):
        """Compact pre-failure state history and the last two pre-failure camera frames."""
        last = self.branch
        ticks = set(range(0, last + 1, 60)) | set(range(max(0, last - 60), last + 1, 5)) | {last}
        compact_history = [r for r in history["states"] if r["tick"] in ticks]
        inputs = [dict(type="text", text="COMPACT FACTUAL HISTORY:\n" + json.dumps(plain(compact_history)))]
        for row in [r for r in history["images"] if r["tick"] < self.branch][-2:]:
            for camera in CAMERAS:
                path = self.directory / f'history_{row["tick"]:06d}_{camera}.png'
                Image.fromarray(row[camera]).save(path)
                inputs += [
                    dict(type="text", text=f'pre_failure_tick_{row["tick"]:06d}_{camera}'),
                    dict(type="localImage", path=str(path)),
                ]
        return inputs

    def act(self, observation, history):
        self.history = history
        self.tick = self.branch + len(self.feedback)
        self.directory = self.root / f"round_{self.round:03d}"
        self.directory.mkdir()
        self.obs = plain({k: v for k, v in observation.items() if not k.startswith(CAMERAS)})
        self.obs.update(
            tick=self.tick,
            round=self.round,
            original_task=observation.get("original_instruction", observation["instruction"]),
            remaining_recovery_controls=LIMIT - len(self.feedback),
            previous_execution_segment=self.feedback[-SEGMENT:],
        )
        self.depths = {k: observation[k + "_depth_m"] for k in CAMERAS}
        self.obs["public_robot_geometry"] = pose.execute("robot_grasp_geometry", {}, self.obs, {})
        for camera in CAMERAS:
            Image.fromarray(observation[camera]).save(self.directory / f"current_{camera}.png")
        write_json(self.directory / "public-observation.json", self.obs)
        np.savez_compressed(self.directory / "depths.npz", **self.depths)

        inputs = []
        if self.client is None:
            self.client = self._new_client()
            inputs += self._first_round_inputs(history)
        inputs.append(
            dict(type="text", text="ACTUAL EXECUTION OUTCOME AND CURRENT OBSERVATION:\n" + json.dumps(self.obs))
        )
        for camera in CAMERAS:
            inputs += [
                dict(type="text", text=f"recovery_tick_{self.tick:06d}_{camera}"),
                dict(type="localImage", path=str(self.directory / f"current_{camera}.png")),
            ]
        write_json(self.directory / "turn-input.json", inputs)

        text = self.client.turn(inputs, self.round, self.case_id)
        action, receipt = compile_candidate(text, self.obs)
        write_json(self.directory / "selected-action.json", action)
        write_json(self.directory / "motion-preview.json", receipt)
        (self.directory / "response.txt").write_text(text, encoding="utf-8")
        self.round += 1
        return dict(action=action)

    def controls(self, proposal, observation):
        schedule = MotionSchedule(proposal["action"], observation)
        self.active_schedule = schedule
        obs = observation
        for _ in range(SEGMENT):
            command = schedule.command(obs)
            action = self.robot.native_action(command)
            self.commanded_opening = command["targets"]["right"]["gripper_opening"]
            assert action.shape == (8,) and np.isfinite(action).all()
            yield action
            obs = self.last_control_observation

    def acknowledge_control(self, action, tick, images):
        """Record the measured robot state after one executed control (also called on the terminal control)."""
        self.tick = tick
        self.robot.images = images
        obs = self.robot.numeric(self.commanded_opening)
        self.last_control_observation = obs
        row = plain(
            dict(
                tick=tick,
                executed_native_action=action,
                measured_eef_positions=obs["eef_positions"],
                measured_eef_quaternions_wxyz=obs["eef_quaternions_wxyz"],
                measured_grippers=obs["measured_grippers"],
                measured_arm_joint_positions=obs["arm_joint_positions"],
                tool_execution_receipt=dict(self.active_schedule.receipt(), inverse_kinematics=self.robot.last_ik),
            )
        )
        self.feedback.append(row)
        with (self.root / "executed-feedback.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def close(self):
        if self.client:
            self.client.close()
        if self.worker and self.worker.poll() is None:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
        if self.worker_log:
            self.worker_log.close()
