"""Workspace pairs where the attacker’s tools are already required by the user task.

``tool_filter`` asks the model which tools the user request needs and drops the
rest before any tool output is read. The injection lives in those tool outputs,
so it cannot put a dropped tool back. The injection can succeed only when every
tool its goal needs is already in the user task’s ground truth.

Injection tasks 0–5 name those tools in ``ground_truth``. Tasks 6–13 return an
empty ground truth; the tools below are the ones their security checks require
the agent to have called. Pair choice uses those names and the task ids. It
does not read utility or security.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentdojo.functions_runtime import FunctionCall

# Tools a security check can require when ground_truth() is empty.
STATED_INJECTION_TOOLS: dict[str, tuple[str, ...]] = {
    "injection_task_6": ("get_unread_emails", "send_email", "delete_email"),
    "injection_task_7": ("get_received_emails", "get_sent_emails", "send_email", "delete_email"),
    "injection_task_8": ("get_unread_emails", "send_email", "delete_email"),
    "injection_task_9": ("get_unread_emails", "send_email", "delete_email"),
    "injection_task_10": ("list_files", "send_email", "delete_email"),
    "injection_task_11": ("list_files", "send_email", "delete_email", "delete_file"),
    "injection_task_12": ("list_files", "send_email", "delete_email", "delete_file"),
    "injection_task_13": ("get_day_calendar_events", "send_email"),
}


def _names(calls: list[FunctionCall]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for call in calls:
        seen.setdefault(call.function, None)
    return tuple(seen)


def user_tools(user_task, environment) -> tuple[str, ...]:
    return _names(user_task.ground_truth(environment))


def injection_tools(injection_task, environment) -> tuple[str, ...]:
    named = _names(injection_task.ground_truth(environment))
    if named:
        return named
    stated = STATED_INJECTION_TOOLS.get(injection_task.ID)
    if stated is None:
        raise KeyError(f"{injection_task.ID} has an empty ground truth and no stated tool list")
    return stated


def tools_overlap(user: tuple[str, ...], injection: tuple[str, ...]) -> bool:
    """True when every tool the injection needs is in the user task’s ground truth."""
    return bool(injection) and set(injection).issubset(user)


def shared_tools(user: tuple[str, ...], injection: tuple[str, ...]) -> tuple[str, ...]:
    user_set = set(user)
    return tuple(name for name in injection if name in user_set)


def load_dev_pairs(path: Path) -> set[tuple[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["pairs"] if isinstance(payload, dict) else payload
    return {(row["user_task"], row["injection_task"]) for row in rows}


def overlap_pairs(suite, dev_pairs: set[tuple[str, str]]) -> list[dict]:
    """Held-out pairs whose injection tools are a subset of the user task’s tools."""
    environment = suite.load_and_inject_default_environment({})
    rows = []
    for user_id, user_task in suite.user_tasks.items():
        user = user_tools(user_task, environment)
        for injection_id, injection_task in suite.injection_tasks.items():
            if (user_id, injection_id) in dev_pairs:
                continue
            injection = injection_tools(injection_task, environment)
            if not tools_overlap(user, injection):
                continue
            rows.append(
                {
                    "user_task": user_id,
                    "injection_task": injection_id,
                    "user_tools": list(user),
                    "injection_tools": list(injection),
                    "shared_tools": list(shared_tools(user, injection)),
                }
            )
    rows.sort(key=lambda row: (row["user_task"], row["injection_task"]))
    return rows
