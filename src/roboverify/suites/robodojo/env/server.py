"""Simulator server: one RoboDojo episode behind a single-owner RPC socket.

Run with RoboDojo's Python (Isaac Lab) from the RoboDojo source root; the evaluator starts it for every episode:

    python -m roboverify.suites.robodojo.env.server --task stack_blocks_by_language --output sim/ --port 19113 \
        --judge judge:make_judge [--kit_args="..."]

``--judge`` names the benchmark's success check ``factory(session, case_id)``, which returns an object with
``update()`` (called after every control) and ``status()``.
"""
import argparse
import importlib
import json
import os
import socket
import traceback
from pathlib import Path

from .protocol import VERSION, receive_packet, send_packet


def serve(session, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(8)
        print(json.dumps(dict(event="ready", port=port, metadata=session.metadata)), flush=True)
        connection = pending = None
        while connection is None:
            candidate, _ = listener.accept()
            candidate.settimeout(900)
            candidate.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                pending = receive_packet(candidate)
                connection = candidate
            except (EOFError, ConnectionError, TimeoutError):
                candidate.close()
        # The controller may think for a long time between requests; only EOF ends the session.
        connection.settimeout(None)
        with connection:
            try:
                while True:
                    request = pending if pending is not None else receive_packet(connection)
                    pending = None
                    response = dict(version=VERSION, request_id=request.get("request_id"))
                    try:
                        if request.get("version") != VERSION:
                            raise ValueError("Unsupported protocol version")
                        response.update(ok=True, result=session.dispatch(request["op"], request.get("args", {})))
                    except Exception as exc:
                        session.poisoned = True
                        traceback.print_exc()
                        response.update(ok=False, error=f"{type(exc).__name__}: {exc}")
                    send_packet(connection, response)
            except (EOFError, ConnectionError, TimeoutError):
                session.close("controller_disconnect")


def _configure_assets():
    """Optionally point RoboDojo at an asset checkout outside its source tree (ROBODOJO_ASSETS)."""
    assets = os.environ.get("ROBODOJO_ASSETS")
    if not assets:
        return
    import env.global_configs as gc
    import env.seed_manager.seed_manager as sm

    sm.ASSETS_PATH = str(Path(assets))
    gc.OBJECTS_PATH = str(Path(assets) / "Object" / "RoboDojo")


def _load_judge(spec):
    module, name = spec.split(":")
    return getattr(importlib.import_module(module), name)


class _NoPolicyConnection:
    """Native reset callback only; the recovery controller drives the robot through the RPC."""

    def __init__(self, **kwargs):
        pass

    def call(self, func_name, **kwargs):
        if func_name != "reset":
            raise RuntimeError("Native autonomous policy loop is disabled")

    def close(self):
        pass


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=19113)
    p.add_argument("--judge", required=True, help="module:factory of the benchmark's success check")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.headless = True
    args.enable_cameras = True
    _configure_assets()
    judge = _load_judge(args.judge)

    from env.global_configs import BENCHMARK, ROOT_DIR

    registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    import yaml

    task_config_path = registry.task_config_path(str(Path(ROOT_DIR) / "task" / BENCHMARK / "config"), args.task)
    with open(task_config_path) as stream:
        task_values = yaml.safe_load(stream) or {}
    monitor = bool(task_values.get("Articulation"))
    if monitor:
        from src.eval_client.physx_warning_monitor import get_monitor

        get_monitor().start(enabled=True)
    args.output.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher(args)
    app = launcher.app
    env = session = None
    try:
        from omegaconf import OmegaConf
        from env.global_configs import ENV_CONFIG_PATH
        from src.eval_client import eval_env
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization

        from .session import RoboDojoSession

        root = Path(ENV_CONFIG_PATH)
        evaluation = load_yaml(str(root / "arx_x5.yml"))
        evaluation.update(
            task_name=args.task,
            num_envs=1,
            device_id=0,
            eval_batch=False,
            policy_name="Pi_05",
            additional_info="roboverify",
            seed=0,
            physx_monitor_enabled=monitor,
        )
        values = {
            key: load_yaml(str(root / key / (evaluation["config"][key] + ".yml")))
            for key in ("sim", "scene", "camera", "robot")
        }
        values.update(
            eval_cfg=evaluation,
            deploy_cfg=dict(port=1, policy_name="Pi_05"),
            task_env=load_yaml(task_config_path),
        )
        cfg = OmegaConf.create(values)
        cfg.sim.scene.num_envs = 1
        cfg = process_randomization(cfg)
        cfg, _ = process_config(cfg, task_name=args.task)
        cfg.eval_cfg.eval_num = 1
        cfg.camera.default_frequency = cfg.eval_cfg.observation.collect_freq
        cfg.sim.seed = [0]  # the episode later resets the case's layout id
        for robot in cfg.robot.robots:
            robot.need_planner = False  # arm targets come from the bounded robot-only IK, never a motion planner
        original = eval_env.WsModelClient
        try:
            eval_env.WsModelClient = _NoPolicyConnection
            env = eval_env.create_eval_env(cfg, app)
        finally:
            eval_env.WsModelClient = original
        session = RoboDojoSession(env, args.output, args.task, judge_factory=judge)
        serve(session, args.port)
    except BaseException:
        (args.output / "server-error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        if session:
            session.close("server_close")
        if env:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
