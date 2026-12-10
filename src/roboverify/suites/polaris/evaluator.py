"""Run one PolaRiS-120 episode.

The benchmark package restores the intervention snapshot (runtime/restore_reference.restore); the episode has 300
controls at 15 Hz. The package's judge.py is updated on the restored state and after every control; the episode ends
at the first success, or as a timeout after 300 controls. The policy receives only public observations and its own
history.
"""
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import config
from roboverify.files import append_jsonl, write_json
from roboverify.agent import DryRunComplete
from .observation import public_observation
from .robot.polaris_robot import CAMERAS, LIMIT, downsample, state_digest, to_numpy, video_frame

CONTROL_HZ = 15


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_benchmark():
    """Cases of the benchmark package and the sha256 of its cases.json; puts the package root (judge.py) and its
    runtime/ directory (restore_reference.py) on sys.path."""
    root = config.benchmark_dir()
    for path in (root / "runtime", root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    cases = json.loads((root / "cases.json").read_text())
    return cases, _sha(root / "cases.json")


def make_scorer(env, case):
    """The package judge for the case's task. ``scorer()`` feeds the current simulator state to the judge and returns
    ``(success, details)``; call it on the restored state and after every control (success is latched)."""
    import judge

    j = judge.Judge(case["task"])
    return lambda: j.update(judge.state_from_env(env, j.objects))


def load_history(case, branch):
    """Public prefix from the package's source trace: policy observations [0, branch], executed controls [0, branch)
    and the composited camera frames of the last two 10-tick marks before the intervention."""
    import h5py

    states = []
    actions = []
    images = []
    keep = set(sorted(range(0, branch, 10))[-2:])
    with h5py.File(config.benchmark_dir() / case["prefix"], "r") as f:
        for t in range(branch + 1):
            g = f[str(t)]
            numeric = dict(
                arm_joint_pos=np.asarray(g["policy_observation/arm_joint_pos"][()]).reshape(-1).tolist(),
                gripper_pos=np.asarray(g["policy_observation/gripper_pos"][()]).reshape(-1).tolist(),
            )
            states.append(dict(tick=t, numeric=numeric))
            if t < branch:
                actions.append(np.asarray(g["control"][()], np.float64).reshape(8))
            if t in keep:
                images.append(dict(tick=t, **{c: downsample(g[f"cameras/{c}/rgb_splat"][()]) for c in CAMERAS}))
    assert states[-1]["tick"] == branch and len(actions) == branch, "History must end at the intervention frame"
    return dict(states=states, actions=np.asarray(actions).reshape(-1, 8), images=images)


def scoring_state(env):
    """Full simulator state for the episode record (never a model input)."""
    r = env.scene["robot"].data
    return dict(
        joint_position=to_numpy(r.joint_pos[0]).tolist(),
        joint_velocity=to_numpy(r.joint_vel[0]).tolist(),
        objects={n: to_numpy(env.scene[n].data.root_state_w[0]).tolist() for n in sorted(env.scene.rigid_objects)},
        rubric_reached=list(env.rubric.criteria_reached),
    )


def run_episode(case, policy, output_dir, cases_sha256, env):
    """Run ``case`` once in ``env`` (built by simulator.make_env for the case's task) and return its result."""
    import torch
    from restore_reference import restore

    from . import simulator

    out = Path(output_dir) / case["id"]
    out.mkdir(parents=True)
    branch = case["intervention"]
    assert case["budget"] == LIMIT
    result = dict(
        case_id=case["id"],
        benchmark="PolaRiS-120",
        cases_sha256=cases_sha256,
        budget=LIMIT,
        status="starting",
        success=None,
        used_controls=0,
        first_success_control=None,
        started_at=time.time(),
        method=policy.method,
        samples=policy.samples,
        intervention=branch,
        task=case["task"],
        instruction=case["instruction"],
    )
    write_json(out / "result.json", result)
    write_json(out / "case.json", case)
    write_json(out / "policy.json", policy.identity)
    writer = None
    used = 0
    try:
        restore(env, case, config.benchmark_dir() / case["snapshot"])
        scorer = make_scorer(env, case)
        result["scoring_rule"] = case["judge"]
        images = simulator.render_now(env)
        at_entry, details = scorer()
        entry = dict(
            state_sha256=state_digest(env),
            intervention=branch,
            success_at_entry=bool(at_entry),
            scoring_details=details,
            rubric_reached_at_entry=list(env.rubric.criteria_reached),
            wrist_camera_pose_correction_m=getattr(env, "wrist_camera_sync_m", None),
        )
        assert not entry["success_at_entry"]
        write_json(out / "entry-verification.json", entry)
        history = load_history(case, branch)
        history["instruction"] = case["instruction"]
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
        policy.bind(env, branch, out, history, images)

        import imageio.v2 as imageio

        writer = imageio.get_writer(str(out / "execution.mp4"), fps=CONTROL_HZ, codec="libx264", quality=7)
        writer.append_data(video_frame(images))
        result.update(status="running")
        write_json(out / "result.json", result)
        outcome = None
        while outcome is None:
            tick = branch + used
            idx = used
            obs = public_observation(policy.observe(), history)
            if not history["images"] or history["images"][-1]["tick"] != tick:
                history["images"].append(dict(tick=tick, **{k: obs[k].copy() for k in CAMERAS}))
            proposal = policy.act(obs, history)
            write_json(
                decisions / f"{idx:03d}.json",
                dict(tick=tick, remaining_controls=LIMIT - idx, action=proposal["action"]),
            )
            for action in policy.controls(proposal, obs):
                assert used < LIMIT and outcome is None
                action = np.asarray(action, np.float32)
                assert action.shape == (8,) and np.isfinite(action).all()
                before = branch + used
                step_obs, _, _, _, info = env.step(torch.tensor(action[None], dtype=torch.float32, device=env.device))
                used += 1
                after = branch + used
                ok, details = scorer()
                if ok and result["first_success_control"] is None:
                    result["first_success_control"] = used
                append_jsonl(
                    out / "actions.jsonl",
                    dict(
                        control=used,
                        before_tick=before,
                        after_tick=after,
                        action=action,
                        success=bool(ok),
                        native_rubric=info["rubric"],
                        wrist_camera_pose_correction_m=info.get("wrist_camera_sync_m"),
                        decision=f"decisions/{idx:03d}.json",
                    ),
                )
                append_jsonl(out / "scoring-state.jsonl", dict(control=used, **scoring_state(env), scoring=details))
                writer.append_data(video_frame(step_obs["splat"]))
                policy.acknowledge_control(action, after, step_obs["splat"])
                history["actions"] = np.vstack([history["actions"], action[None].astype(np.float64)])
                history["states"].append(dict(tick=after, numeric=policy.robot.history_row()))
                if ok:
                    outcome = "success"
                    break
                if used >= LIMIT:
                    outcome = "timeout"
                    break
            result.update(used_controls=used)
            write_json(out / "result.json", result)
        result.update(status=outcome, success=outcome == "success", used_controls=used, ended_at=time.time())
    except DryRunComplete:
        result.update(status="dry_run_complete", ended_at=time.time())
    except BaseException as exc:
        result.update(status="error", error=repr(exc), traceback=traceback.format_exc(), ended_at=time.time())
    finally:
        result["used_controls"] = used
        try:
            policy.close()
        finally:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    write_json(out / "cleanup-error.json", dict(traceback=traceback.format_exc()))
            write_json(out / "result.json", result)
    return result
