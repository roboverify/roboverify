"""Grounded self-verification: a fresh-context call of the same model that chooses one candidate action unchanged.

The verifier sees the pre-failure history, one record per executed round, the current observation and images, every
candidate's output and tool evidence, and a geometric check table computed in code.
"""
import base64
import json
import re
import time
from pathlib import Path

from roboverify.encoding import compact, pack
from roboverify.files import write_json
from roboverify import deepseek_api
from .geometry_check import table

PROMPT = (
    "You select one of the candidate actions for a robot completing an interrupted manipulation task. Only select; "
    "never rewrite an action.\n"
    "Success means the original task is fully completed, within the remaining control budget. Choose the candidate "
    "that most increases that probability; slow or idle progress is a real cost.\n"
    "The benchmark ends the episode the moment task success holds, so while you are asked to select, the task is "
    "NOT yet complete, however finished it looks; never prefer a candidate that holds still or only declares "
    "completion over one that acts on what is still unfinished.\n"
    "Procedure:\n"
    "1. State what the original task requires and the current stage, using the original task, public history and "
    "images. If a PREVIOUS SELECTION NOTE is given, keep that reading unless current evidence clearly contradicts it.\n"
    "2. For each candidate, judge it against measured evidence and the GEOMETRIC CHECK table, not against its own "
    "explanation: does it act on what the task requires (an object the instruction refers to, identified in the "
    "images, not merely one of similar colour or shape); do commanded targets match measured object and gripper "
    "poses; is gripper timing right; is there collision or drop risk; does it make concrete progress within these "
    "10 controls.\n"
    "3. Candidate explanations are unverified claims. Penalize any candidate whose numbers contradict its claims.\n"
    "4. Prefer the candidate that continues the plan in progress, unless that plan has visibly failed or two or three "
    "rounds have shown no measurable progress toward completing the task (including repeating the same motion while "
    "the task stays incomplete): then prefer a candidate that changes approach, unless the evidence shows the current "
    "plan is still advancing. When progress is possible, do not choose candidates that only hover or re-observe.\n"
    "5. Contact with other objects matters only if it prevents completing the task.\n"
    "Return only JSON:\n"
    '{"subgoal": str (what the original task requires), "stage": str, "per_candidate": [{"index": int, "verdict": '
    '"one short line: progress / risk"}], "selected_index": int, "reason": str}'
)
FOLLOWUP = (
    "Your previous reply could not be used: {error}. Return only the JSON object specified in the system message, "
    "with selected_index one of {valid}."
)
MAX_TURNS = 3


def _text(t):
    return {"type": "text", "text": t}


def _image(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def _labelled_images(inputs, prefix):
    out = []
    label = None
    for x in inputs:
        if x["type"] == "text":
            label = x["text"]
        elif x["type"] == "localImage" and label and label.startswith(prefix):
            out += [_text(label), _image(x["path"])]
    return out


def _prefix_blocks(initial_inputs):
    history = next(
        x["text"] for x in initial_inputs if x["type"] == "text" and x["text"].startswith("COMPACT FACTUAL HISTORY:\n")
    )
    return [_text("ORIGINAL TASK AND PRE-FAILURE PUBLIC HISTORY:\n" + history.split("\n", 1)[1])] + _labelled_images(
        initial_inputs, "pre_failure_tick_"
    )


def _summary(obs):
    g = obs["public_robot_geometry"]["arms"]
    return dict(
        tick=obs["tick"],
        remaining_recovery_controls=obs["remaining_recovery_controls"],
        pad_centres={a: g[a]["nominal_contact_position"] for a in ("right",)},
        measured_openings={a: obs["measured_grippers"][a]["measured_normalized_opening"] for a in ("right",)},
        jaw_at_closed_limit_empty_or_thin_part={
            a: obs["measured_grippers"][a].get("closed_limit_reached") for a in ("right",)
        },
    )


def round_record(round_index, obs, candidate, note):
    """Decision-time state summary and the executed candidate's visible output for one round."""
    record = dict(
        decision_state=_summary(obs),
        selected_candidate=candidate["candidate"],
        selected_candidate_output=candidate["raw_text"],
        selected_targets=candidate["action"]["targets"],
        selection_note=note,
    )
    return _text(f"ROUND {round_index:03d} RECORD:\n" + compact(record))


def _candidate_view(c):
    receipt = {k: v for k, v in (c.get("receipt") or {}).items() if k != "original_proposal"}
    return dict(
        candidate_index=c["candidate"],
        candidate_output=c["raw_text"],
        tool_evidence=[
            dict(name=e.get("name"), arguments=e.get("arguments"), content=e.get("content"), error=e.get("error"))
            for e in c.get("evidence") or []
        ],
        parsed_targets=(c.get("action") or {}).get("targets"),
        motion_receipt=receipt,
    )


def build(initial_inputs, records, inputs, candidates, obs, note):
    round_context = dict(remaining_recovery_controls=obs["remaining_recovery_controls"], previous_selection_note=note)
    suffix = (
        [
            _text(f'CURRENT ROUND {obs["round"]:03d}:\n' + compact(round_context)),
            _text("CURRENT PUBLIC OBSERVATION:\n" + compact(pack(obs))),
        ]
        + _labelled_images(inputs, "recovery_tick_")
        + [
            _text("CANDIDATES IN FIXED INDEX ORDER:\n" + compact([_candidate_view(c) for c in candidates])),
            _text("GEOMETRIC CHECK:\n" + compact(table(candidates, obs))),
        ]
    )
    content = _prefix_blocks(initial_inputs) + list(records) + suffix
    return dict(
        model=deepseek_api.MODEL,
        messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": content}],
        thinking={"type": "enabled"},
        reasoning_effort="high",
        max_tokens=65536,
        temperature=1.0,
        stream=False,
    )


def parse(raw, valid):
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    if not s.startswith("{"):
        a, b = s.find("{"), s.rfind("}")
        assert a >= 0 and b > a, "no JSON object found"
        s = s[a : b + 1]
    v = json.loads(s)
    assert isinstance(v, dict), "not a JSON object"
    i = v.get("selected_index")
    assert type(i) is int and i in valid, f"selected_index must be one of {sorted(valid)}"
    for k in ("subgoal", "stage"):
        assert isinstance(v.get(k), str) and v[k].strip(), f"{k} must be a non-empty string"
    return v


def verify(folder, initial_inputs, records, inputs, candidates, obs, note, cache_dir, ledger, context):
    """Return the chosen candidate index and the parsed reply (None after three unusable replies)."""
    folder = Path(folder) / "verifier"
    folder.mkdir(exist_ok=False)
    valid = {c["candidate"] for c in candidates}
    body = build(initial_inputs, records, inputs, candidates, obs, note)
    messages = body["messages"]
    errors = []
    parsed = None
    for k in range(MAX_TURNS):
        try:
            value, wall = deepseek_api.chat(dict(body, messages=messages), folder / f"turn-{k}", cache_dir)
        except BaseException as error:
            ledger.unknown("verification", context, str(error))
            raise
        ledger.add("verification", dict(context, turn=k), value.get("usage"), wall, value.get("model"))
        choice = value["choices"][0]
        reply = choice["message"].get("content") or ""
        try:
            assert choice["finish_reason"] == "stop", f'finish_reason={choice["finish_reason"]}'
            parsed = parse(reply, valid)
            break
        except (AssertionError, ValueError) as error:
            errors.append(str(error))
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": FOLLOWUP.format(error=error, valid=sorted(valid))},
            ]
    chosen = parsed["selected_index"] if parsed else min(valid)
    write_json(
        folder / "selection.json",
        dict(selected_index=chosen, parsed=parsed, parse_errors=errors, fallback=parsed is None, at=time.time()),
    )
    return chosen, parsed
