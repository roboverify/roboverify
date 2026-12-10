"""Run one RoboDojo-220 episode.

The evaluator starts a simulator server for the case, resets the recorded layout, replays the base policy's actions
up to the intervention tick and checks the replayed scene against the recorded one. The recovery policy then has
300 controls; after every control the server reports the outcome of the benchmark's ``judge.py``. The policy receives only public observations and its own history.
"""
import json
import os
import socket
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from . import LAUNCH_LD_LIBRARY_PATH, config
from .env.protocol import RPCClient
from .env.session import compare_evidence
from roboverify.files import append_jsonl, write_json
from roboverify.agent import DryRunComplete
from .observation import public_observation
from .robot.arx_x5 import ACTION_DIM, CAMERAS, LIMIT

SERVER_STARTUP_S = 1500
REPLAY_CHUNK = 15


def load_cases():
    path = config.cases_file()
    cases = json.loads(path.read_text())
    for case in cases:
        case["source"] = str((path.parent / case["source"]).resolve())
    return cases


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_server(task, output, port, log):
    package_root = Path(__file__).resolve().parents[3]
    root = config.robodojo_root()
    env = os.environ.copy()
    # RoboDojo's eval_env imports client_server from its XPolicyLab submodule; the benchmark directory holds the judge.
    paths = [package_root, root, root / "XPolicyLab", config.benchmark_dir()]
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in paths)
    for name in ("PYTHONHOME", "DEEPSEEK_API_KEY"):
        env.pop(name, None)
    # Isaac Sim resolves its bundled libraries through its own search paths; entries that OpenCV added in this process
    # would make it load older system copies, and the renderer then fails to start.
    env.pop("LD_LIBRARY_PATH", None)
    if LAUNCH_LD_LIBRARY_PATH is not None:
        env["LD_LIBRARY_PATH"] = LAUNCH_LD_LIBRARY_PATH
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"  # Isaac Sim otherwise waits for an interactive licence prompt
    command = [str(config.robodojo_python()), "-u", "-m", "roboverify.suites.robodojo.env.server", "--task", task]
    # The server runs from the RoboDojo root, so its output path must be absolute.
    command += ["--output", str(Path(output).resolve()), "--port", str(port)]
    command += ["--judge", "judge:make_judge"]  # judge.py of the benchmark package, which is on PYTHONPATH
    if config.kit_args():
        command.append("--kit_args=" + config.kit_args())
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=root, env=env)
    deadline = time.monotonic() + SERVER_STARTUP_S
    while '"event": "ready"' not in Path(log.name).read_text(errors="replace"):
        if process.poll() is not None:
            raise RuntimeError("Simulator server exited during startup; see sim.log")
        if time.monotonic() > deadline:
            raise TimeoutError("Simulator server startup")
        time.sleep(2)
    return process


def _stop(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=30)


def load_history(out, source, branch, instruction, actions):
    """Public prefix: replayed state rows [0, branch], the base policy's actions and its recorded camera frames."""
    states = [json.loads(x) for x in (out / "sim" / "public" / "states.jsonl").read_text().splitlines()]
    history = dict(
        instruction=instruction, states=[s for s in states if s["tick"] <= branch], actions=actions, images=[]
    )
    for f in sorted((source / "observations").glob("*.npz")):
        if int(f.stem) > branch:
            break
        with np.load(f, allow_pickle=False) as z:
            history["images"].append(dict(tick=int(f.stem), **{k: z[k].copy() for k in CAMERAS if k in z}))
    return history


def run_episode(case, policy, output_dir, restore_intervention_state=False):
    """Run ``case`` once and return its result dictionary.

    With ``restore_intervention_state`` the replayed prefix is still compared with the recording (the comparison is
    kept), and then the recorded intervention state is written into the simulator and must match the recording. Use
    it only on a simulator that cannot replay the recorded prefix within tolerance (e.g. a newer PhysX).
    """
    out = Path(output_dir) / case["id"]
    out.mkdir(parents=True)
    branch = case["intervention"]
    assert case["budget"] == LIMIT
    source = Path(case["source"])
    result = dict(
        case_id=case["id"],
        benchmark="RoboDojo-220",
        task=case["task"],
        status="starting",
        success=None,
        used_controls=0,
        started_at=time.time(),
        method=policy.method,
        samples=policy.samples,
        intervention=branch,
        budget=LIMIT,
        intervention_state="restored" if restore_intervention_state else "replayed",
    )
    write_json(out / "result.json", result)
    write_json(out / "case.json", case)
    write_json(out / "policy.json", policy.identity)
    server = rpc = episode = None
    log = (out / "sim.log").open("w")
    tick = 0
    try:
        port = _free_port()
        server = _start_server(case["task"], out / "sim", port, log)
        rpc = RPCClient("127.0.0.1", port, timeout=1300)
        reset = rpc.request("reset", seed=case["layout_id"])
        episode = reset["episode_id"]
        with np.load(source / "executed-actions.npz", allow_pickle=False) as z:
            actions = z["actions"].copy()
        checks = {"0": compare_evidence(source / "scene/000000.npz", out / "sim/private/scene/000000.npz")}
        while tick < branch:
            response = rpc.request(
                "chunk_step", episode_id=episode, step_id=tick, actions=actions[tick : min(tick + REPLAY_CHUNK, branch)]
            )
            tick = response["step_id"]
            assert not any(x["terminated"] or x["truncated"] for x in response["steps"]), "Episode ended in the prefix"
        recorded = source / "scene" / f"{branch:06d}.npz"
        checks[str(branch)] = compare_evidence(recorded, out / "sim/private/scene" / f"{branch:06d}.npz")
        proof = dict(passed=all(x["passed"] for x in checks.values()), checks=checks, intervention=branch)
        if restore_intervention_state:
            restored = rpc.request(
                "restore_state", episode_id=episode, step_id=tick, path=str(recorded.resolve())
            )
            assert restored["step_id"] == tick, "Restoring the state advanced the episode"
            restored_check = compare_evidence(recorded, Path(restored["evidence"]))
            proof = dict(
                passed=restored_check["passed"],
                intervention_state="restored",
                replay=proof,
                restored=restored_check,
                intervention=branch,
            )
        write_json(out / "prefix-verification.json", proof)
        assert proof["passed"], "Intervention state differs from the recorded one"
        rpc.request("begin_recovery", episode_id=episode, step_id=tick, case_id=case["id"])
        assert not rpc.request("status", episode_id=episode, step_id=tick)["complete"], "Already complete at entry"

        history = load_history(out, source, branch, reset["instruction"], actions[:branch].reshape(-1, ACTION_DIM))
        np.savez_compressed(out / "prefix-actions.npz", actions=history["actions"])
        write_json(
            out / "public-history.json",
            dict(
                states=history["states"],
                actions=history["actions"].tolist(),
                image_ticks=[r["tick"] for r in history["images"]],
            ),
        )
        decisions = out / "decisions"
        decisions.mkdir()
        policy.bind(rpc, episode, tick, out)
        result.update(status="running")
        write_json(out / "result.json", result)
        outcome = dict(status="running", complete=False)
        while not outcome["complete"]:
            obs = public_observation(policy.observe(tick), history)
            if not history["images"] or history["images"][-1]["tick"] != tick:
                history["images"].append(dict(tick=tick, **{k: obs[k].copy() for k in CAMERAS}))
            idx = tick - branch
            proposal = policy.act(obs, history)
            write_json(
                decisions / f"{idx:03d}.json",
                dict(tick=tick, remaining_controls=LIMIT - idx, action=proposal["action"]),
            )
            for action in policy.controls(proposal, obs):
                assert tick - branch < LIMIT
                action = np.asarray(action, np.float32)
                assert action.shape == (ACTION_DIM,) and np.isfinite(action).all()
                assert np.all((action[[6, 13]] >= 0) & (action[[6, 13]] <= 1))
                before = tick
                response = rpc.request("chunk_step", episode_id=episode, step_id=tick, actions=action[None])
                tick = response["step_id"]
                policy.acknowledge_control(action, tick)
                outcome = rpc.request("status", episode_id=episode, step_id=tick)
                if not outcome["complete"] and tick - branch >= LIMIT:
                    outcome = dict(status="timeout", complete=True, reason="control_limit")
                append_jsonl(
                    out / "actions.jsonl",
                    dict(
                        control=tick - branch,
                        before_tick=before,
                        after_tick=tick,
                        action=action,
                        outcome=outcome,
                        decision=f"decisions/{idx:03d}.json",
                    ),
                )
                history["actions"] = np.vstack([history["actions"], action[None]])
                history["states"].append(dict(tick=tick, numeric=response["steps"][-1]["obs"]))
                if outcome["complete"]:
                    break
            result.update(used_controls=tick - branch)
            write_json(out / "result.json", result)
        result.update(
            outcome,
            success=outcome["status"] == "success",
            used_controls=tick - branch,
            ended_at=time.time(),
        )
    except DryRunComplete:
        result.update(status="dry_run_complete", ended_at=time.time())
    except BaseException as exc:
        result.update(status="error", error=repr(exc), traceback=traceback.format_exc(), ended_at=time.time())
    finally:
        result["used_controls"] = max(0, tick - branch)
        try:
            if rpc is not None and episode is not None:
                try:
                    rpc.request("finish", episode_id=episode, step_id=tick, reason=result["status"])
                except Exception:
                    pass
                rpc.close()
            policy.close()
        finally:
            write_json(out / "result.json", result)
            _stop(server)
            log.close()
    return result
