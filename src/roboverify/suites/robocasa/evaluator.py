"""Run one RoboCasa-180 episode.

The benchmark package's ``Recovery`` object restores the failure state, owns the 400-control budget and runs the
package's judge.py after every control. The policy receives only public observations and its own history.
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
from .robot.casa_robot import CAMERAS, LIMIT, state_digest


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_benchmark():
    root = config.benchmark_dir()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from benchmark import Recovery

    cases = json.loads((root / "cases.json").read_text())
    return Recovery, cases, _sha(root / "cases.json")


def load_history(env, branch):
    """Public prefix: observations [0, branch] and actions [0, branch); camera frames every 10 ticks."""
    states = []
    actions = []
    images = []
    for row in env.history(stride=1):
        t = row["source_step"]
        o = row["observation"]
        states.append(dict(tick=t, numeric={k: np.asarray(v).tolist() for k, v in o.items() if k.startswith("state.")}))
        if row["action"] is not None:
            actions.append(np.asarray(row["action"], np.float64))
        if t % 10 == 0 or t == branch:
            images.append(dict(tick=t, **{c: np.asarray(o["video." + c]).copy() for c in CAMERAS if "video." + c in o}))
    assert states[-1]["tick"] == branch and len(actions) == branch, "History must end at the intervention frame"
    return dict(states=states, actions=np.asarray(actions), images=images)


def run_episode(case, policy, output_dir, cases_sha256, Recovery):
    """Run ``case`` once and return its result dictionary."""
    out = Path(output_dir) / case["id"]
    out.mkdir(parents=True)
    branch = case["intervention"]
    result = dict(
        case_id=case["id"],
        benchmark="RoboCasa-180",
        cases_sha256=cases_sha256,
        budget=LIMIT,
        status="starting",
        success=None,
        used_controls=0,
        started_at=time.time(),
        method=policy.method,
        samples=policy.samples,
        intervention=branch,
        instruction=case["instruction"],
    )
    write_json(out / "result.json", result)
    write_json(out / "case.json", case)
    write_json(out / "policy.json", policy.identity)
    env = None
    writer = None
    try:
        env = Recovery(case["id"])
        assert env.case == case and env.case["budget"] == LIMIT
        raw = env.env.unwrapped.env
        entry = dict(
            state_sha256=state_digest(raw), intervention=branch, native_success_at_entry=bool(raw._check_success())
        )
        assert not entry["native_success_at_entry"]
        write_json(out / "entry-verification.json", entry)
        history = load_history(env, branch)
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
        policy.bind(env, branch, out, history)

        import imageio.v2 as imageio

        writer = imageio.get_writer(str(out / "execution.mp4"), fps=20, codec="libx264", quality=7)
        obs0 = env.observe()
        writer.append_data(np.concatenate([obs0["video." + k] for k in CAMERAS], axis=1))
        result.update(status="running")
        write_json(out / "result.json", result)
        while env.outcome is None:
            tick = branch + env.used
            idx = env.used
            obs = public_observation(policy.observe(), history)
            if not history["images"] or history["images"][-1]["tick"] != tick:
                history["images"].append(dict(tick=tick, **{k: obs[k].copy() for k in CAMERAS}))
            proposal = policy.act(obs, history)
            write_json(
                decisions / f"{idx:03d}.json",
                dict(tick=tick, remaining_controls=LIMIT - idx, action=proposal["action"]),
            )
            for action in policy.controls(proposal, obs):
                assert env.used < LIMIT and env.outcome is None
                action = np.asarray(action, np.float64)
                assert action.shape == (12,) and np.isfinite(action).all()
                before = branch + env.used
                step_obs, info = env.step(action)
                after = branch + env.used
                append_jsonl(
                    out / "actions.jsonl",
                    dict(
                        control=env.used,
                        before_tick=before,
                        after_tick=after,
                        action=action,
                        success=info["success"],
                        outcome=info["outcome"],
                        decision=f"decisions/{idx:03d}.json",
                    ),
                )
                writer.append_data(np.concatenate([step_obs["video." + k] for k in CAMERAS], axis=1))
                policy.acknowledge_control(action, after)
                history["actions"] = np.vstack([history["actions"], action[None]])
                history["states"].append(
                    dict(
                        tick=after,
                        numeric={k: np.asarray(v).tolist() for k, v in step_obs.items() if k.startswith("state.")},
                    )
                )
                if env.outcome is not None:
                    break
            result.update(used_controls=env.used)
            write_json(out / "result.json", result)
        assert env.outcome in ("success", "timeout")
        assert env.outcome == "success" or env.used == LIMIT
        result.update(
            status=env.outcome,
            success=env.outcome == "success",
            used_controls=env.used,
            ended_at=time.time(),
        )
    except DryRunComplete:
        result.update(status="dry_run_complete", ended_at=time.time())
    except BaseException as exc:
        result.update(status="error", error=repr(exc), traceback=traceback.format_exc(), ended_at=time.time())
    finally:
        if env is not None:
            result["used_controls"] = env.used
        try:
            policy.close()
        finally:
            for resource in (writer, env):
                if resource is not None:
                    try:
                        resource.close()
                    except Exception:
                        write_json(out / "cleanup-error.json", dict(traceback=traceback.format_exc()))
            write_json(out / "result.json", result)
    return result
