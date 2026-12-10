"""PolaRiS-120 environment construction (Isaac Sim 6.0.1, Gaussian-splat compositing).

The rendering, semantic-label and camera compatibility patches, the synchronized zero-time render after each control
and the fast shutdown follow the benchmark package's runtime/open_case.py. Restoration uses the package's own
restore_reference.restore. ``launch()`` must run before any isaaclab/omni/pxr import.
"""
import ast
import copy
import types
from pathlib import Path

import numpy as np
import torch

from . import config

CONTROL_DT = 1 / 15
HORIZON = 450

_launcher = None


def launch():
    """Start the headless Isaac Sim app with cameras enabled."""
    global _launcher
    from isaaclab.app import AppLauncher

    cache = config.kit_cache_dir()
    _launcher = AppLauncher(
        headless=True,
        enable_cameras=True,
        kit_args=f"--/app/tokens/cache={cache}/kit --/UJITSO/datastore/localCachePath={cache}/DerivedDataCache",
        experience=config.kit_experience(),
    )
    import carb

    carb.settings.get_settings().set_bool("/isaaclab/cameras_enabled", True)
    return _launcher.app


def close(app, failed):
    app.close(wait_for_replicator=False, skip_cleanup=True, exit_code=1 if failed else 0)


def make_env(task):
    """Construct the package's environment for ``task`` with every open_case.py compatibility patch."""
    import gymnasium as gym
    import polaris.environments  # noqa: F401  (registers the DROID tasks)
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(task, device="cuda", num_envs=1, use_fabric=True)
    horizon = round(cfg.episode_length_s / (cfg.decimation * cfg.sim.dt))
    assert horizon == HORIZON
    cfg.terminations.time_out = None
    dynamic_setup = cfg.dynamic_setup
    box = {}

    def setup_with_depth(*args, **kwargs):
        box["scene_asset_directory"] = Path(args[0]).parent / "assets"
        dynamic_setup(*args, **kwargs)
        for sensor in vars(cfg.scene).values():
            if isinstance(sensor, CameraCfg):
                sensor.data_types = list(dict.fromkeys(sensor.data_types + ["distance_to_image_plane"]))

    cfg.dynamic_setup = setup_with_depth
    from isaaclab.sim import SimulationContext
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import Usd, UsdGeom, UsdPhysics, UsdSemantics
    import omni.replicator.core as rep  # isort: skip  (import order as in the package)

    original_reset = SimulationContext.reset

    def cold_label_reset(self, *a, **kw):
        stage = get_current_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/scene")
        if root:
            for obj in root.GetChildren():
                if (
                    obj.HasAPI(UsdPhysics.RigidBodyAPI)
                    and not (box["scene_asset_directory"] / obj.GetName() / "splat.ply").exists()
                ):
                    for prim in Usd.PrimRange(obj):
                        if prim == obj or prim.IsA(UsdGeom.Mesh):
                            UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr().Set(["raytraced"])
        return original_reset(self, *a, **kw)

    SimulationContext.reset = cold_label_reset
    from omni.replicator.core.scripts.annotators import Annotator

    _original_get_data = Annotator.get_data

    def snapshot_get_data(self, device=None, do_array_copy=False, use_legacy_structure=True):
        return _original_get_data(self, device="cpu", do_array_copy=True, use_legacy_structure=use_legacy_structure)

    Annotator.get_data = snapshot_get_data
    original_annotator = rep.AnnotatorRegistry.get_annotator

    def clean_annotator(name, init_params=None, *a, **kw):
        if name == "semantic_segmentation":
            init_params = {"colorize": False, "semanticTypes": ["class"]}
        return original_annotator(name, init_params, *a, **kw)

    rep.AnnotatorRegistry.get_annotator = clean_annotator
    _original_process = Camera._process_annotator_output

    def owned_annotator_output(self, name, output):
        if isinstance(output, dict):
            output = {**output, "info": copy.deepcopy(output.get("info"))}
            payload = output["data"]
        else:
            payload = output
        if isinstance(payload, np.ndarray):
            payload = payload.copy()
        elif isinstance(payload, torch.Tensor):
            payload = payload.clone()
        else:
            import warp as wp

            payload = wp.clone(payload)
        if isinstance(output, dict):
            output["data"] = payload
        else:
            output = payload
        result, info = _original_process(self, name, output)
        result = result.clone()
        torch.cuda.synchronize()
        if name == "semantic_segmentation":
            ids = set(map(int, torch.unique(result).cpu().tolist()))
            mapping = (info or {}).get("idToLabels", {})
            allowed = {int(k) for k in mapping if str(k).isdigit()}
            if not allowed or not ids.issubset(allowed):
                raise RuntimeError(
                    f"Invalid semantic payload before compositing: unique={len(ids)} mapping={mapping} "
                    f"sample={sorted(ids)[:12]}"
                )
        return result, info

    Camera._process_annotator_output = owned_annotator_output
    from polaris.splat_renderer.scene.cameras import Camera as SplatCamera
    from polaris.splat_renderer.utils.graphics_utils import getWorld2View2

    def stable_extrinsics(self, R, T):
        R, T = np.array(R, copy=True), np.array(T, copy=True)
        assert np.isfinite(R).all() and np.isfinite(T).all(), "Invalid camera input pose"
        world = np.array(getWorld2View2(R, np.zeros(3), T, self.scale), copy=True).T.copy()
        assert np.isfinite(world).all() and abs(np.linalg.det(world)) > 0.5, f"Invalid camera transform {world}"
        inverse = np.linalg.inv(world).astype(np.float32)
        self.R, self.T = R, T
        self.world_view_transform = torch.tensor(world, device=self.data_device)
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0)).squeeze(0)
        )
        self.camera_center = torch.tensor(inverse[3, :3].copy(), device=self.data_device)
        torch.cuda.synchronize()

    SplatCamera.set_extrinsics = stable_extrinsics
    env = gym.make(task, cfg=cfg).unwrapped
    for name in env.scene.rigid_objects:
        if not (Path(env.usd_file).parent / "assets" / name / "splat.ply").exists():
            prim = get_current_stage().GetPrimAtPath(f"/World/envs/env_0/scene/{name}")
            for child in Usd.PrimRange(prim):
                if child == prim or child.IsA(UsdGeom.Mesh):
                    UsdSemantics.LabelsAPI.Apply(child, "class").CreateLabelsAttr().Set(["raytraced"])

    def semantic_composite(self):
        ret = {}
        for name, cam in self.scene.sensors.items():
            if not isinstance(cam, Camera):
                continue
            data = cam.data
            seg = data.output["semantic_segmentation"][0].cpu().numpy()
            labels = data.info[0]["semantic_segmentation"]["idToLabels"]
            mask = np.zeros(seg.shape, dtype=bool)
            for key, value in labels.items():
                if "raytraced" not in str(value.get("class", "")):
                    continue
                if str(key).startswith("("):
                    rgba = ast.literal_eval(key)
                    packed = int.from_bytes(bytes(rgba), "little", signed=False)
                    mask |= seg.astype(np.uint32) == packed
                else:
                    mask |= seg == int(key)
            ret[name] = {"rgb": data.output["rgb"][0].cpu().numpy(), "mask": mask}
        return ret

    env.get_robot_from_sim = types.MethodType(semantic_composite, env)
    from isaaclab.envs import ManagerBasedRLEnv

    def synchronized_step(self, action, expensive=True):
        physics_before = self.sim.current_time
        obs, rew, done, trunc, info = ManagerBasedRLEnv.step(self, action)
        physics_delta = self.sim.current_time - physics_before
        assert abs(physics_delta - CONTROL_DT) < 1e-5, f"Control physics time mismatch: {physics_delta}"
        before = self.sim.current_time
        rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
        assert self.sim.current_time == before, "Render synchronization advanced physics"
        for sensor in self.scene.sensors.values():
            if isinstance(sensor, Camera):
                sensor.update(0, force_recompute=True)
        info["wrist_camera_sync_m"] = sync_wrist_camera(self)
        obs["splat"] = self.custom_render(expensive)
        info.update(self._evaluate_rubric())
        return obs, rew, done, trunc, info

    env.step = types.MethodType(synchronized_step, env)
    install_robot_splat_from_physics(env)
    return env


def install_robot_splat_from_physics(env):
    """Place the robot's splat segments from the physical link poses (articulation data).

    After a snapshot restore the renderer-side robot prim poses revert to the default configuration (plus later
    motion) while the physics state is the restored one. Each splat segment is a fixed geometry prim under one
    articulation link; its link-relative offset comes from the USD stage. Rendering only; physics untouched.
    """
    from isaacsim.core.utils.stage import get_current_stage
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    stage = get_current_stage()
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    rob = env.scene["robot"]
    bodies = list(rob.data.body_names)

    def world(p):
        return np.array(xc.GetLocalToWorldTransform(p)).T

    table = {}
    for key in env.views:
        path = "/World/envs/env_0/robot/" + key.replace("-", "/")
        prim = stage.GetPrimAtPath(path)
        link = prim
        while link and link.GetName() not in bodies:
            link = link.GetParent()
        assert link and link.IsValid(), ("no articulation link above splat segment", path)
        table[key] = (bodies.index(link.GetName()), np.linalg.inv(world(link)) @ world(prim))
    env._robot_splat_links = table
    original = env.transform_sim_to_splat

    def transform_sim_to_splat(self, transform_static=False):
        saved = self.views
        self.views = {}
        try:
            original(transform_static=transform_static)
        finally:
            self.views = saved
        d = self.scene["robot"].data
        pos = d.body_pos_w[0].detach().cpu().numpy().astype(float)
        quat = d.body_quat_w[0].detach().cpu().numpy().astype(float)
        poses = {}
        for key, (i, off) in self._robot_splat_links.items():
            B = np.eye(4)
            B[:3, :3] = Rotation.from_quat(quat[i][[1, 2, 3, 0]]).as_matrix()
            B[:3, 3] = pos[i]
            M = B @ off
            q = Rotation.from_matrix(M[:3, :3]).as_quat()[[3, 0, 1, 2]]
            poses[key] = (
                torch.as_tensor(M[:3, 3], dtype=torch.float32, device=self.device),
                torch.as_tensor(q, dtype=torch.float32, device=self.device),
            )
        self.splat_renderer.transform_many(poses)

    env.transform_sim_to_splat = types.MethodType(transform_sim_to_splat, env)


def sync_wrist_camera(env):
    """Set the wrist camera's pose data from the measured gripper base_link pose and the configured mount offset.

    After a restore (and before the first control) the camera's cached pose (data.pos_w / quat_w_*) still holds the
    robot's default pose, while the package composites the wrist splat background from that cached pose. Touches
    camera pose data only, never physics. Returns the correction in metres.
    """
    from scipy.spatial.transform import Rotation

    cam = env.scene["wrist_cam"]
    rob = env.scene["robot"].data
    i = list(rob.body_names).index("base_link")
    p = rob.body_pos_w[0, i].detach().cpu().numpy().astype(float)
    q = rob.body_quat_w[0, i].detach().cpu().numpy().astype(float)
    B = np.eye(4)
    B[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    B[:3, 3] = p
    off = env.cfg.scene.wrist_cam.offset
    assert off.convention == "opengl"
    O = np.eye(4)
    w, x, y, z = off.rot
    O[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    O[:3, 3] = off.pos
    C = B @ O
    Rgl = C[:3, :3]
    Rros = Rgl @ np.diag([1.0, -1.0, -1.0])
    Rworld = Rros @ np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])

    def wxyz(M):
        return Rotation.from_matrix(M).as_quat()[[3, 0, 1, 2]]

    d = cam._data
    deviation = float(np.linalg.norm(d.pos_w[0].detach().cpu().numpy() - C[:3, 3]))

    def tensor(v):
        return torch.as_tensor(np.asarray(v), dtype=d.pos_w.dtype, device=d.pos_w.device)

    d.pos_w[0] = tensor(C[:3, 3])
    d.quat_w_world[0] = tensor(wxyz(Rworld))
    if hasattr(d, "quat_w_ros"):
        d.quat_w_ros[0] = tensor(wxyz(Rros))
    if hasattr(d, "quat_w_opengl"):
        d.quat_w_opengl[0] = tensor(wxyz(Rgl))
    env.wrist_camera_sync_m = deviation
    return deviation


def render_now(env):
    """Zero-physics-time synchronized render of the current state; returns the composited camera frames."""
    import omni.replicator.core as rep
    from isaaclab.sensors import Camera

    start = env.sim.current_time
    r = env.scene["robot"].data
    q0 = r.joint_pos.clone()
    rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
    assert env.sim.current_time == start, "Rendering advanced physics"
    # As the package's data collection does after every reset: twelve zero-physics app renders with camera refresh
    # before the first composite render, so the robot's splat views keep following the physical robot after a restore.
    for _ in range(12):
        env.sim.render()
        for sensor in env.scene.sensors.values():
            if isinstance(sensor, Camera):
                sensor.update(0, force_recompute=True)
    assert env.sim.current_time == start, "Rendering advanced physics"
    assert torch.equal(r.joint_pos, q0), "Rendering changed the robot state"
    sync_wrist_camera(env)
    images = env.custom_render(True, transform_static=True)
    assert env.sim.current_time == start, "Rendering advanced physics"
    return images
