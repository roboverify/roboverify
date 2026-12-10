"""One RoboDojo episode behind the RPC: native stepping, public sensing, pose-target IK and recording.

Public observation (``observation``): RGB of the three cameras with their depth and calibration, the 14-D
joint state, both link6 poses, measured jaw travel, the instruction and the native remaining steps. Object and
fixture states are recorded only under ``private/``, for replay verification.
"""
import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import (
    attach_camera_parameters,
    physical_camera_pose,
    renderer_camera_pose,
    renderer_intrinsics,
    synchronize_render_products,
)
from .kinematics import ARMS, DualKinematics

CAMERAS = {
    "cam_high": ("cam_high", "cam_head", "head_camera", "top_camera"),
    "cam_left_wrist": ("cam_left_wrist", "left_camera"),
    "cam_right_wrist": ("cam_right_wrist", "right_camera"),
}
SNAPSHOT_STRIDE = 10  # ticks between recorded public observation snapshots
RECOVERY_STEP_LIMIT = 600  # native episode limit after the intervention (above the 300-control recovery budget)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v), allow_nan=False)
    )


def array(x):
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x)


def collect_replay_evidence(env):
    """Simulator-private kinematic state of the scene, robots, task objects and native counters."""
    fields = {}

    def flatten(value, path):
        if isinstance(value, dict):
            for key, child in sorted(value.items()):
                flatten(child, path + "/" + str(key))
        else:
            value = array(value)
            if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
                raise ValueError("Non-numeric or nonfinite replay evidence: " + path)
            fields[path] = value.copy()

    flatten(env.sim.scene.get_state(is_relative=False), "scene")
    # RoboDojo registers task objects in its own SceneManager, outside the IsaacLab scene collection.
    count = 0
    for index, objects in enumerate(env.scene_manager._rigid_and_dynamic_objects):
        for name, obj in sorted(objects.items()):
            prefix = f"robodojo/rigid_object/{index}/{name}"
            position, quaternion = obj.get_world_pose()
            flatten(position, prefix + "/position")
            flatten(quaternion, prefix + "/quaternion_wxyz")
            flatten(obj.get_linear_velocity(), prefix + "/linear_velocity")
            flatten(obj.get_angular_velocity(), prefix + "/angular_velocity")
            count += 1
    for index, objects in enumerate(env.scene_manager._articulation_objects):
        for name, obj in sorted(objects.items()):
            prefix = f"robodojo/articulation_object/{index}/{name}"
            position, quaternion = obj.get_world_pose()
            flatten(position, prefix + "/position")
            flatten(quaternion, prefix + "/quaternion_wxyz")
            flatten(obj.get_joint_positions(), prefix + "/joint_positions")
            flatten(obj.get_joint_velocities(), prefix + "/joint_velocities")
            flatten(obj.lower_joint_positions, prefix + "/lower_joint_limits")
            flatten(obj.upper_joint_positions, prefix + "/upper_joint_limits")
            count += 1
    for name in ("take_action_cnt", "end_flag", "success"):
        flatten(getattr(env, name), "native/" + name)
    if count == 0:
        raise ValueError("Replay evidence must include task object state")
    return fields


def compare_evidence(reference, replay):
    """Compare two recorded evidence files: exact for counters, 1 mm / 5 mm/s for continuous state."""
    rows = {}
    passed = True
    with np.load(reference, allow_pickle=False) as a, np.load(replay, allow_pickle=False) as b:
        assert set(a.files) == set(b.files), "Replay schema mismatch"
        for k in a.files:
            x, y = a[k], b[k]
            assert x.shape == y.shape, k
            delta = float(np.max(np.abs(x.astype(float) - y.astype(float)))) if x.size else 0.0
            discrete = x.dtype.kind in "biu" or k.startswith("native/")
            tolerance = 0.0 if discrete else (0.005 if "velocity" in k else 0.001)
            ok = delta <= tolerance
            passed &= ok
            rows[k] = dict(max_absolute_error=delta, tolerance=tolerance, passed=ok)
    return dict(passed=bool(passed), fields=rows)


def register_native_evaluation(env):
    """Set up the native task checks as EvalEnv.run_eval does, without entering its policy loop."""
    env.run_reward()
    if hasattr(env, "get_score"):
        env.get_score()
    names = ("check_list", "final_check_list", "trigger_check_list")
    counts = {name: [len(group) for group in getattr(env.reward_manager, name)] for name in names}
    if not all(sum(counts[name][i] for name in names) > 0 for i in range(env.num_envs)):
        raise ValueError("Native task completion conditions are empty; refusing vacuous success")
    if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
        for index in list(env.get_running_env_idx_list()):
            env.query_support_arm_traj(env_idx=index)
    return dict(registered=True, condition_group_counts=counts)


def _simulation_time():
    """Monotonic physics time of the running simulation, in seconds."""
    from isaacsim.core.simulation_manager.bindings._simulation_manager import acquire_simulation_manager_interface

    return float(acquire_simulation_manager_interface().get_simulation_time_monotonic())


class RoboDojoSession:
    def __init__(self, env, output, task, judge_factory):
        self.env, self.output = env, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.episode_id, self.step_id = None, 0
        self.terminated = self.truncated = self.success = False
        self.poisoned, self.finished = True, False
        self.video_writer = None
        self.judge_factory = judge_factory
        self.judge = None
        self.metadata = dict(
            task=task,
            simulator="RoboDojo",
            robot="dual_arx_x5",
            control_dt=1 / env.obs_manager.collect_freq,
            max_episode_steps=int(env.step_lim),
            action_dim=14,
            frame="environment_origin",
            eef_link="link6",
            cameras=list(CAMERAS),
            gripper_semantics="continuous_0_closed_1_open",
        )
        env._stream_vision = lambda *args, **kwargs: None  # one recorded frame per control, by this session
        self._sensors_attached = False

    def _check_identity(self, episode_id, step_id):
        if self.poisoned or episode_id != self.episode_id or step_id != self.step_id:
            raise ValueError("Stale episode/tick or uncertain simulator state")

    # ----------------------------------------------------------------- sensing
    def _attach_sensors(self):
        capture = self.env.capture_manager
        attach_camera_parameters(capture)
        import omni.replicator.core as rep

        for view in capture.tiled_cameras:
            depth = view._annotators.get("distance_to_image_plane")
            if depth is None:
                depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cpu")
                depth.attach([view._render_product_path])
            view._recovery_depth = depth
        initial = int(self.env.sim.sim.get_physics_step_count())
        # Newly attached annotators can return an empty first matrix: render (never step) until they are ready.
        for _ in range(16):
            self.env.sim.sim.render()
            assert int(self.env.sim.sim.get_physics_step_count()) == initial
            ready = []
            for view in capture.tiled_cameras:
                matrix = np.asarray(view._harness_camera_params.get_data().get("cameraViewTransform", []), float)
                ready.append(
                    bool(
                        matrix.size == 16
                        and np.isfinite(matrix).all()
                        and abs(np.linalg.det(matrix.reshape(4, 4))) > 0.5
                    )
                )
            if all(ready):
                break
        assert all(ready), "CameraParams not ready after render-only initialization"
        self._sensors_attached = True

    def _observe(self, record=False):
        env = self.env
        if not self._sensors_attached:
            self._attach_sensors()
        clock = lambda: int(env.sim.sim.get_physics_step_count())
        before = clock()
        synchronize_render_products(
            manager=env.capture_manager,
            render=env.sim.sim.render,
            physics_clock=clock,
            simulation_time=_simulation_time,
            physical_poses=lambda: [
                physical_camera_pose(c, use_fabric=env.use_fabric) for c in env.camera_manager.cameras[0]
            ],
            output_root=self.output,
        )

        raw = env.get_obs()
        state = raw["state"]
        states = np.concatenate(
            [np.r_[state[f"{arm}_arm_joint_state"], state[f"{arm}_ee_joint_state"]] for arm in ARMS]
        ).astype(np.float32)
        if states.shape != (14,) or not np.isfinite(states).all():
            raise ValueError("Invalid native dual-arm state")
        images = {}
        for key, names in CAMERAS.items():
            source = next((n for n in names if n in raw["vision"]), None)
            if source is None:
                raise ValueError(f"Missing {key}; native cameras={list(raw['vision'])}")
            images[key] = np.asarray(raw["vision"][source]["color"], np.uint8)[..., :3]
        poses = np.asarray([state[f"{arm}_ee_pose"] for arm in ARMS], np.float32)
        obs = dict(
            **images,
            states=states,
            eef_positions=poses[:, :3],
            eef_quaternions_wxyz=poses[:, 3:],
            instruction=raw["instruction"],
            remaining_steps=max(0, self.metadata["max_episode_steps"] - self.step_id),
        )

        cm = env.camera_manager
        origin = array(env.sim.scene.env_origins[0])
        calibration = {}
        for name, aliases in CAMERAS.items():
            source = next(n for n in aliases if n in cm.camera_names[0])
            view = env.capture_manager.tiled_cameras[cm.camera_names[0].index(source)]
            parameters = view._harness_camera_params.get_data()
            k = renderer_intrinsics(parameters, tuple(map(int, view.camera_resolution)))
            pose = renderer_camera_pose(parameters, origin)
            data = view._recovery_depth.get_data(device="cpu")
            data = data["data"] if isinstance(data, dict) else data
            depth = np.asarray(data, dtype=np.float32).reshape(obs[name].shape[:2])
            assert np.any(np.isfinite(depth) & (depth > 0))
            obs[name + "_depth_m"] = depth.copy()
            calibration[name] = dict(
                intrinsic_cv=k.tolist(),
                cam2world_cv=pose.tolist(),
                width=int(depth.shape[1]),
                height=int(depth.shape[0]),
                depth_kind="distance_to_image_plane",
                frame="environment_origin",
                source="same native render product CameraParams and depth",
                tick=self.step_id,
            )
        jaws = {}
        manager = env.robot_manager
        for arm, robot in self.kinematics.robots.items():
            articulation = manager.robot_key[manager.robot_list.index(robot)]
            values = array(articulation.data.joint_pos[0])[robot.gripper_joint_indices]
            targets = array(articulation.data.joint_pos_target[0])[robot.gripper_joint_indices]
            lo, hi = robot.gripper_scale
            if robot.gripper_move["sign"] == 1:
                measured = (values.mean() - lo) / (hi - lo)
            else:
                measured = (hi - values.mean()) / (hi - lo)
            jaws[arm] = dict(
                joint_names=list(robot.gripper_joints_name),
                measured_joint_positions=values.tolist(),
                applied_joint_targets=targets.tolist(),
                measured_normalized_opening=float(measured),
                normalized_opening_aggregation="mean_of_both_measured_finger_joints",
                commanded_normalized_opening=float(states[6 if arm == "left" else 13]),
                meaning="Measured joint travel, not pad distance or proof of object retention",
            )
        assert clock() == before, "Observation advanced physics"
        obs["tool_calibration"] = calibration
        obs["measured_grippers"] = jaws
        self.obs = obs
        if record:
            self._record(obs)
        return obs

    def _record(self, obs):
        tick = self.step_id
        numeric = {k: v for k, v in obs.items() if isinstance(v, np.ndarray) and not k.startswith("cam_")}
        measured = {}
        for arm, robot in self.kinematics.robots.items():
            articulation = self.env.robot_manager.robot_key[self.env.robot_manager.robot_list.index(robot)]
            idx = [*robot.arm_joint_indices, *robot.gripper_joint_indices]
            measured[arm] = dict(
                joint_positions=array(articulation.data.joint_pos[0])[idx],
                joint_velocities=array(articulation.data.joint_vel[0])[idx],
            )
        public = self.output / "public"
        private = self.output / "private" / "scene"
        public.mkdir(exist_ok=True)
        private.mkdir(parents=True, exist_ok=True)
        row = dict(
            tick=tick,
            control_time_s=tick * self.metadata["control_dt"],
            physics_time_s=_simulation_time(),
            instruction=obs["instruction"],
            numeric=numeric,
            measured_joints=measured,
            measured_grippers=obs["measured_grippers"],
            calibration=obs["tool_calibration"],
        )
        with (public / "states.jsonl").open("a") as f:
            f.write(
                json.dumps(row, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v), allow_nan=False)
                + "\n"
            )
        np.savez_compressed(private / f"{tick:06d}.npz", **collect_replay_evidence(self.env))
        if tick % SNAPSHOT_STRIDE == 0 or self.terminated or self.truncated:
            snapshots = public / "observations"
            snapshots.mkdir(exist_ok=True)
            np.savez_compressed(
                snapshots / f"{tick:06d}.npz", **{k: v for k, v in obs.items() if isinstance(v, np.ndarray)}
            )
        if self.video_writer is None:
            import imageio.v2 as imageio

            self.video_writer = imageio.get_writer(
                str(self.output / "sensors.mp4"),
                fps=1 / self.metadata["control_dt"],
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=2,
                output_params=["-movflags", "+faststart"],
            )
        frames = [np.asarray(Image.fromarray(obs[k]).resize((640, 360))) for k in CAMERAS]
        self.video_writer.append_data(np.concatenate(frames, axis=1))

    # ----------------------------------------------------------------- episode
    def reset(self, seed):
        if self.episode_id is not None:
            raise ValueError("One fresh episode per server")
        self.env.reset(seed=[seed])
        layout = Path(self.env.seed_manager.seed_info[seed]["scene_layout"])
        (self.output / "scene_layout.json").write_bytes(layout.read_bytes())
        write_json(self.output / "native_evaluation.json", register_native_evaluation(self.env))
        self.episode_id = uuid.uuid4().hex
        self.poisoned = False
        self.kinematics = DualKinematics(self.env)
        self.kinematics.check()
        self._observe(record=True)
        self.metadata["instruction"] = self.obs["instruction"]
        return dict(
            episode_id=self.episode_id,
            step_id=0,
            instruction=self.obs["instruction"],
            metadata=dict(self.metadata, layout_id=seed),
        )

    def restore_state(self, path):
        """Write a recorded scene state (a replay evidence file) into the simulator without stepping physics.

        Used at the intervention when the simulator cannot replay the recorded prefix within tolerance (e.g. a newer
        PhysX than the one the episodes were recorded with): both arms' joint positions and velocities and every task
        object's pose and velocities are set to the recorded values; joint targets keep the last replayed action, as
        in the recording. Writes the resulting evidence to ``private/scene/<tick>-restored.npz`` and re-renders the
        observation the controller will receive.
        """
        if self.judge is not None or self.finished:
            raise ValueError("State can only be restored before the recovery starts")
        import torch

        env = self.env
        with np.load(path, allow_pickle=False) as z:
            ref = {k: z[k] for k in z.files}
        for name in ("take_action_cnt", "end_flag", "success"):
            if not np.array_equal(array(getattr(env, name)), ref["native/" + name]):
                raise ValueError(f"Native counter {name} differs from the recorded state; cannot restore")
        for name, articulation in env.sim.scene.articulations.items():
            prefix = f"scene/articulation/{name}/"
            position, velocity = (
                torch.as_tensor(ref[prefix + key], dtype=torch.float32, device=articulation.device)
                for key in ("joint_position", "joint_velocity")
            )
            articulation.write_joint_state_to_sim(position, velocity)
        for index, objects in enumerate(env.scene_manager._rigid_and_dynamic_objects):
            for name, obj in sorted(objects.items()):
                prefix = f"robodojo/rigid_object/{index}/{name}/"
                obj.set_world_pose(ref[prefix + "position"], ref[prefix + "quaternion_wxyz"])
                obj.set_linear_velocity(ref[prefix + "linear_velocity"])
                obj.set_angular_velocity(ref[prefix + "angular_velocity"])
        for index, objects in enumerate(env.scene_manager._articulation_objects):
            for name, obj in sorted(objects.items()):
                prefix = f"robodojo/articulation_object/{index}/{name}/"
                obj.set_world_pose(ref[prefix + "position"], ref[prefix + "quaternion_wxyz"])
                obj.set_joint_positions(ref[prefix + "joint_positions"])
                obj.set_joint_velocities(ref[prefix + "joint_velocities"])
        env.sim.scene.update(dt=0.0)  # refresh the articulation data buffers from the written state
        restored = self.output / "private" / "scene" / f"{self.step_id:06d}-restored.npz"
        np.savez_compressed(restored, **collect_replay_evidence(env))
        self._observe(record=False)  # the controller's first observation shows the restored scene
        return dict(step_id=self.step_id, evidence=str(restored))

    def begin_recovery(self, case_id):
        """Extend the native episode limit at the intervention and start the benchmark judge."""
        if self.terminated or self.truncated:
            raise ValueError("Episode ended before the intervention")
        self.env.step_lim = self.step_id + RECOVERY_STEP_LIMIT
        self.metadata["max_episode_steps"] = self.env.step_lim
        self.obs["remaining_steps"] = RECOVERY_STEP_LIMIT
        self.judge = self.judge_factory(self, case_id)
        return dict(branch_tick=self.step_id, judge=True, physical_steps=0)

    def status(self):
        """Recovery outcome so far, as reported by the benchmark judge."""
        return self.judge.status()

    def chunk_step(self, actions):
        if self.finished or self.terminated or self.truncated:
            raise ValueError("Episode finished")
        a = np.asarray(actions, np.float32)
        if not (a.ndim == 2 and a.shape[1] == 14 and 1 <= len(a) <= 15 and np.isfinite(a).all()):
            raise ValueError("Expected 1..15 finite 14D absolute actions")
        if not np.all((a[:, [6, 13]] >= 0) & (a[:, [6, 13]] <= 1)):
            raise ValueError("Invalid gripper opening")
        if self.judge is not None and len(a) != 1:
            raise ValueError("During recovery, step one control at a time")
        rows = []
        for action in a:
            command = {
                key: value
                for arm, offset in (("left", 0), ("right", 7))
                for key, value in (
                    (f"{arm}_arm_joint_state", action[offset : offset + 6]),
                    (f"{arm}_ee_joint_state", action[offset + 6 : offset + 7]),
                )
            }
            before = int(self.env.take_action_cnt[0])
            self.env.take_action(command)
            if int(self.env.take_action_cnt[0]) != before + 1:
                raise ValueError("Native action was not executed exactly once")
            self.step_id += 1
            ended = bool(self.env.end_flag[0])
            self.success = bool(ended and self.env.success[0])
            self.truncated = bool(ended and not self.success and self.step_id >= self.env.step_lim)
            self.terminated = bool(ended and not self.truncated)
            obs = self._observe(record=True)
            if self.judge is not None:
                self.judge.update()
            rows.append(
                dict(
                    executed_action=action.copy(),
                    obs=dict(states=obs["states"]),
                    step_id=self.step_id,
                    terminated=self.terminated,
                    truncated=self.truncated,
                    success=self.success,
                )
            )
            if ended:
                break
        return dict(episode_id=self.episode_id, step_id=self.step_id, steps=rows)

    def close(self, reason):
        if self.video_writer is not None:
            self.video_writer.close()
            self.video_writer = None
        if self.episode_id is not None:
            write_json(
                self.output / "summary.json",
                dict(
                    step_id=self.step_id,
                    success=self.success,
                    terminated=self.terminated,
                    truncated=self.truncated,
                    reason=reason,
                ),
            )

    def dispatch(self, op, args):
        if op == "metadata":
            return self.metadata
        if op == "reset":
            return self.reset(args["seed"])
        self._check_identity(args["episode_id"], args["step_id"])
        if op == "observation":
            return self.obs  # the exact post-control observation; no hidden step or render
        if op == "eef_joint_target":
            return self.kinematics.target(args["targets"])
        if op == "chunk_step":
            return self.chunk_step(args["actions"])
        if op == "restore_state":
            return self.restore_state(args["path"])
        if op == "begin_recovery":
            return self.begin_recovery(args["case_id"])
        if op == "status":
            return self.status()
        if op == "finish":
            self.finished = True
            self.close(args["reason"])
            return dict(step_id=self.step_id, success=self.success)
        raise ValueError("Unsupported operation: " + op)
