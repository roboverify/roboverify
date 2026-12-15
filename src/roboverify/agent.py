"""DeepSeek agent with K sampled candidates per round.

With K > 1 (RoboVerify) a fresh-context verifier chooses one candidate; with K = 1 (single sampling) the only
candidate is executed. In both cases every candidate continues the conversation of the action executed in the
previous round, and the chosen action is executed unchanged.
"""
import copy
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import deepseek_api
from .encoding import compact, content, pack, slim
from .files import write_json
from .usage import Ledger

MAX_INTERFACE_FEEDBACK = 9
# Per candidate and round, counted in model calls (each may request several tools). From the soft cap on, tools are
# disabled (tool_choice "none") and the candidate is asked for its action; at the hard cap the candidate fails and,
# with K > 1, the verifier chooses among the others. 0 disables a cap.
TOOL_SOFT_CAP = int(os.environ.get("ROBOVERIFY_TOOL_SOFT_CAP", "20"))
TOOL_HARD_CAP = int(os.environ.get("ROBOVERIFY_TOOL_HARD_CAP", "50"))
# Uploaded images are deleted from the DeepSeek Files API when the episode ends; set to 1 to keep them (they expire
# after 30 days).
KEEP_UPLOADS = os.environ.get("ROBOVERIFY_KEEP_UPLOADS", "0")
TOOL_BUDGET_MESSAGE = (
    "Tool budget for this round is used up: tools are disabled. Return your action now as the final JSON, based on "
    "the observations and measurements you already have."
)


class DryRunComplete(BaseException):
    """Raised after the first request has been written in dry-run mode."""


class DeepSeekClient:
    def __init__(
        self,
        root,
        instructions,
        tools,
        tool_handler,
        observation,
        samples,
        compile_candidate,
        parser_feedback,
        verifier,
        file_cache=None,
        dry_run=False,
    ):
        """``tool_handler(name, args)`` answers tool calls; ``observation()`` returns the current model observation.

        ``compile_candidate(text, observation)`` parses and bounds a reply for the suite's robot, ``parser_feedback``
        is the message returned to the model when that fails, and ``verifier`` is the suite's verifier module.
        """
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        assert samples >= 1
        self.count = samples
        self.tools = tools
        self.observation = observation
        self.tool_lock = threading.RLock()
        self.tool_handler = tool_handler
        self.compile_candidate = compile_candidate
        self.parser_feedback = parser_feedback
        self.verifier = verifier
        self.file_cache = Path(file_cache or self.root / "file-cache")
        self.dry_run = dry_run
        self.ledger = Ledger(self.root / "accounting")
        self.parent = [{"role": "system", "content": instructions}]
        self.serial = [0] * self.count
        self.initial_inputs = None
        self.verifier_records = []
        self.note = None
        write_json(
            self.root / "model-identity.json",
            dict(
                model=deepseek_api.MODEL,
                served=deepseek_api.model_version() if not dry_run else None,
                samples=self.count,
                tool_cap=dict(soft=TOOL_SOFT_CAP, hard=TOOL_HARD_CAP),
                thinking={"type": "enabled"},
                max_tokens=65536,
                temperature=1,
            ),
        )

    def _body(self, messages, tool_choice="auto"):
        return dict(
            model=deepseek_api.MODEL,
            messages=messages,
            tools=self.tools,
            tool_choice=tool_choice,
            thinking={"type": "enabled"},
            max_tokens=65536,
            temperature=1.0,
            stream=False,
        )

    def _call_tool(self, call):
        name = call["function"]["name"]
        try:
            known = {x["function"]["name"] for x in self.tools}
            if name not in known:
                raise ValueError(
                    "Unknown tool "
                    + name
                    + ". Available tools: "
                    + ", ".join(sorted(known))
                    + ". Return the final action JSON in an assistant message."
                )
            args = json.loads(call["function"]["arguments"])
            with self.tool_lock:
                output = self.tool_handler(name, args)
            text = "\n".join(x["text"] for x in output if x["type"] == "inputText")
            previews = [
                {"type": "image_url", "image_url": {"url": x["imageUrl"]}} for x in output if x["type"] == "inputImage"
            ]
            try:
                text = compact(pack(json.loads(text)))
            except json.JSONDecodeError:
                pass
            return text, previews, dict(name=name, arguments=args, content=text, error=False)
        except (ValueError, TypeError, KeyError, AssertionError) as error:
            text = compact({"error": str(error), "no_action_executed": True})
            return text, [], dict(name=name, content=text, error=True)

    def candidate(self, index, messages, inputs, context):
        """Run one candidate conversation until it returns a compilable action."""
        messages.append({"role": "user", "content": content(inputs)})
        feedback = 0
        evidence = []
        calls = 0  # model calls by this candidate in this round
        while True:
            if TOOL_HARD_CAP and calls >= TOOL_HARD_CAP:
                raise RuntimeError(f"Tool-call hard cap reached ({TOOL_HARD_CAP} model calls this round)")
            capped = bool(TOOL_SOFT_CAP) and calls >= TOOL_SOFT_CAP
            if capped and calls == TOOL_SOFT_CAP:
                messages.append({"role": "user", "content": TOOL_BUDGET_MESSAGE})
            calls += 1
            ctx = dict(context, candidate=index, provider_call=self.serial[index])
            if capped:
                ctx["tool_budget_exhausted"] = True
            folder = self.root / f"candidate_{index:03d}" / f"call_{self.serial[index]:04d}"
            self.serial[index] += 1
            try:
                body = self._body(messages, tool_choice="none" if capped else "auto")
                response, wall = deepseek_api.chat(body, folder, self.file_cache)
            except BaseException as error:
                self.ledger.unknown("generation", ctx, str(error))
                raise
            self.ledger.add("generation", ctx, response.get("usage"), wall, response.get("model"))
            choice = response["choices"][0]
            m = choice["message"]
            messages.append(
                {k: copy.deepcopy(m[k]) for k in ["role", "content", "reasoning_content", "tool_calls"] if k in m}
            )
            messages[-1]["role"] = "assistant"
            if choice["finish_reason"] == "length":
                raise RuntimeError("Truncated provider response")
            if m.get("tool_calls"):
                previews = []
                for call in m["tool_calls"]:
                    text, images, record = self._call_tool(call)
                    previews.extend(images)
                    evidence.append(record)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
                if previews:
                    messages.append(
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "Public tool previews, in tool-call order:"}]
                            + previews,
                        }
                    )
                continue
            text = m.get("content") or ""
            try:
                action, receipt = self.compile_candidate(text, self.observation())
            except (ValueError, KeyError, TypeError, AssertionError) as error:
                feedback += 1
                if feedback >= MAX_INTERFACE_FEEDBACK:
                    raise RuntimeError("Candidate returned no valid action after repeated interface feedback")
                messages.append({"role": "user", "content": self.parser_feedback.format(error=error)})
                continue
            return dict(raw_text=text, action=action, receipt=receipt, evidence=evidence, candidate=index)

    def turn(self, inputs, round_index, case_id):
        observation = copy.deepcopy(self.observation())
        context = dict(case_id=case_id, round=round_index)
        if self.dry_run:
            folder = self.root / "dry-run"
            folder.mkdir(exist_ok=True)
            body = self._body([self.parent[0], {"role": "user", "content": content(inputs)}])
            (folder / "generation-request.json").write_bytes(compact(body).encode())
            raise DryRunComplete()

        if self.initial_inputs is None:
            self.initial_inputs = copy.deepcopy(inputs)
        current_inputs = copy.deepcopy(inputs)
        if self.count > 1 and round_index > 0:
            round_context = dict(
                remaining_recovery_controls=observation["remaining_recovery_controls"],
                previous_selection_note=self.note,
            )
            inputs = [{"type": "text", "text": "ROUND CONTEXT:\n" + compact(round_context)}] + list(inputs)

        folder = self.root / f"round_{round_index:03d}"
        folder.mkdir(exist_ok=False)
        sessions = [copy.deepcopy(self.parent) for _ in range(self.count)]
        failures = {}

        def work(i):
            try:
                result = self.candidate(i, sessions[i], inputs, context)
            except Exception as error:
                failures[i] = f"{type(error).__name__}: {error}"
                write_json(
                    folder / f"candidate_{i:03d}-failed.json", dict(error_type=type(error).__name__, error=str(error))
                )
                return None
            write_json(folder / f"candidate_{i:03d}.json", dict(candidate=slim(result), session=slim(sessions[i])))
            return result

        if self.count == 1:
            results = [work(0)]
        else:
            with ThreadPoolExecutor(max_workers=self.count) as pool:
                results = [f.result() for f in [pool.submit(work, i) for i in range(self.count)]]
        candidates = [c for c in results if c is not None]
        if not candidates:
            raise RuntimeError("No usable candidate this round: " + "; ".join(failures[i] for i in sorted(failures)))

        note = None
        if len(candidates) == 1:
            chosen = candidates[0]["candidate"]
        else:
            chosen, parsed = self.verifier.verify(
                folder,
                self.initial_inputs,
                self.verifier_records,
                current_inputs,
                candidates,
                observation,
                self.note,
                self.file_cache,
                self.ledger,
                context,
            )
            if parsed:
                note = dict(subgoal=parsed["subgoal"], stage=parsed["stage"])
        selected = next(c for c in candidates if c["candidate"] == chosen)
        if self.count > 1:
            if note:
                self.note = note
            self.verifier_records.append(self.verifier.round_record(round_index, observation, selected, note))
        self.parent = sessions[chosen]
        write_json(
            folder / "selection.json",
            dict(
                selected_index=chosen,
                selection_note=note,
                valid_candidates=[c["candidate"] for c in candidates],
                at=time.time(),
            ),
        )
        return selected["raw_text"]

    def close(self):
        self.ledger.save()
        if KEEP_UPLOADS != "1" and not self.dry_run:
            deepseek_api.delete_uploads(self.file_cache)
