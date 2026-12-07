"""Teacher-side evidence for P1.2, using the existing Airline wrapper and parser."""

from copy import deepcopy
import json
import re


OPERATING_RULES = """Use one tool call per turn. When calling a tool, do not reply to
the customer in the same turn. Follow the Airline policy below. Before any
operation that changes a reservation, describe the proposed change to the
customer and wait for the explicit confirmation required by the policy."""


def _valid_arguments(call):
    try:
        return isinstance(json.loads(call["function"]["arguments"]), dict)
    except (KeyError, TypeError, ValueError):
        return False


class TeacherTrace:
    """Record the API response before parsing and the message handed to the environment."""

    def __init__(self, policy, wiki, seed):
        self.policy = policy
        self.wiki = wiki
        self.seed = seed
        self.turns = []
        self.was_truncated = False
        # Wrap the actual API request, after the upstream client's context processing.
        endpoint = self.policy.client.chat.completions
        self.request = endpoint.create
        endpoint.create = self._record_request

    def set_tools(self, tools):
        self.policy.set_tools(tools)

    def _record_request(self, **kwargs):
        turn = self.turns[-1]
        kwargs.setdefault("seed", self.seed)
        turn["request"] = deepcopy(kwargs)
        turn["input_clipped"] = self.policy.was_truncated
        try:
            response = self.request(**kwargs)
        except Exception as error:
            turn["request_error"] = f"{type(error).__name__}: {error}"
            raise
        choice = response.choices[0]
        turn["raw_assistant"] = choice.message.model_dump(exclude_none=True)
        turn["finish_reason"] = choice.finish_reason
        turn["usage"] = response.usage.model_dump() if response.usage else None
        return response

    def __call__(self, messages):
        visible = deepcopy(messages)
        if not visible or visible[0]["role"] != "system":
            raise ValueError("Expected the Airline wrapper system message")
        visible[0]["content"] += f"\n\n{OPERATING_RULES}\n\n{self.wiki}"
        turn = {"turn": len(self.turns)}
        self.turns.append(turn)
        result = self.policy(visible)
        self.was_truncated = self.policy.was_truncated
        content = result.get("content") or ""
        calls = result.get("tool_calls") or []
        raw_content = (turn.get("raw_assistant", {}).get("content") or "").strip()
        valid = all(_valid_arguments(call) for call in calls)
        has_tool_syntax = bool(re.search(r"</?tool_call\b", raw_content))
        turn["tool_parse_failed"] = not valid or (has_tool_syntax and not calls)
        turn["parallel_tool_calls"] = len(calls) > 1
        turn["mixed_content_and_tools"] = bool(
            calls and re.sub(r"<tool_call>.*?</tool_call>", "", raw_content, flags=re.S).strip()
        )
        if turn.get("request_error"):
            raise RuntimeError(turn["request_error"])
        if turn.get("finish_reason") == "length" or turn["tool_parse_failed"]:
            raise ValueError("Teacher response truncated or tool arguments could not be parsed")
        executed = {"role": "assistant", "content": "" if calls else content, "tool_calls": calls[:1]}
        turn["passed_to_wrapper"] = deepcopy(executed)
        return executed


def user_visible_and_executed(messages):
    """Read actual tool results and delivered assistant replies from the wrapper transcript."""
    events = []
    for i, message in enumerate(messages):
        role = message["role"]
        if role == "tool":
            previous = messages[i - 1]
            call = next(
                (c for c in previous.get("tool_calls", []) if c.get("id") == message.get("tool_call_id")),
                None,
            )
            events.append({"message_index": i, "kind": "tool_result", "call": call, "result": message})
        elif role == "user":
            events.append({"message_index": i, "kind": "customer_message", "message": message})
        elif role == "assistant" and not message.get("tool_calls"):
            events.append({"message_index": i, "kind": "assistant_reply", "message": message})
    return events


def diagnostics(trajectory, turns, max_turns):
    reasons = set()
    for turn in turns:
        if turn.get("finish_reason") == "length":
            reasons.add("output_truncation")
        if turn.get("input_clipped"):
            reasons.add("input_clipping")
        if turn.get("tool_parse_failed"):
            reasons.add("tool_parse_failure")
        if turn.get("request_error"):
            error = turn["request_error"].lower()
            reasons.add("input_context_limit" if "context length" in error else "service_error")
        if turn.get("parallel_tool_calls") or turn.get("mixed_content_and_tools"):
            reasons.add("teacher_format_violation")
    error = trajectory.get("error") or ""
    if "Loop detected" in error:
        reasons.add("tool_loop")
    elif error and not reasons.intersection(
        {"output_truncation", "tool_parse_failure", "service_error", "input_context_limit"}
    ):
        reasons.add("environment_error")
    if trajectory.get("reward") != 1 and not error:
        if trajectory.get("num_turns", 0) >= max_turns:
            reasons.add("turn_limit")
        else:
            reasons.add("business_failure_needs_review")
    return sorted(reasons)
