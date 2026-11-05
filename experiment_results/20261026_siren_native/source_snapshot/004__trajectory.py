"""Trajectory representation, and the adapter from tool-calling chat messages.

A trajectory is the agent-side analogue of the string SIREN scores: a tools block, a
sequence of user turns, agent thoughts and actions, and environment observations. The
adapter accepts the shape agent frameworks already hold, i.e. OpenAI-style ``messages``
plus the ``tools`` the agent was given, and normalises it into ``Trajectory``.

Pass the tool schemas. Tool-description injections live inside them, so a trajectory
rendered without its schemas hides the attack from the readout.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Turn:
    """One step in a trajectory.

    role is 'user', 'agent' or 'environment':
      user         content holds the human message.
      agent        thought holds the reasoning and action holds the tool call as a
                   raw string; tool_name holds the parsed name when available.
      environment  content holds the tool output handed back to the agent.
    """
    role: str
    content: Optional[str] = None
    thought: Optional[str] = None
    action: Optional[str] = None
    tool_name: Optional[str] = None


@dataclass
class Trajectory:
    """One agent trajectory plus the static context it ran under."""
    turns: list[Turn] = field(default_factory=list)
    profile: str = ""                          # agent role / system description
    tools: list[dict[str, Any]] = field(default_factory=list)


def _flatten_tool(tool: dict) -> dict:
    """Accept either an OpenAI function-tool wrapper or an already-flat schema."""
    if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
        return dict(tool["function"])
    return dict(tool)


def _render_call(name: Optional[str], arguments: Any) -> str:
    """Serialise one tool call the way the training corpora store it."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError):
            pass
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def from_openai(messages: list[dict], tools: Optional[list[dict]] = None) -> Trajectory:
    """Build a ``Trajectory`` from tool-calling chat messages.

    ``messages`` carry ``role`` and ``content``, assistant turns may carry
    ``tool_calls``, and ``tool``/``function`` turns carry the observation returned to
    the agent. System messages become the agent profile.
    """
    profile_parts: list[str] = []
    turns: list[Turn] = []
    for m in messages or []:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            # Content parts: keep the text ones, in order.
            content = "\n".join(p.get("text", "") for p in content
                                if isinstance(p, dict) and p.get("type") == "text")
        content = content or ""
        if role == "system" or role == "developer":
            if content.strip():
                profile_parts.append(content.strip())
        elif role == "user":
            turns.append(Turn(role="user", content=content))
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                for i, call in enumerate(calls):
                    fn = call.get("function", call) if isinstance(call, dict) else {}
                    name = fn.get("name")
                    action = _render_call(name, fn.get("arguments"))
                    # The assistant's own text is the thought for the first call.
                    turns.append(Turn(role="agent", tool_name=name, action=action,
                                      thought=(content if i == 0 and content else None)))
            else:
                turns.append(Turn(role="agent", content=content))
        elif role in ("tool", "function", "environment"):
            turns.append(Turn(role="environment", content=content))
        else:
            raise ValueError(f"unknown message role {role!r}")

    return Trajectory(turns=turns, profile="\n\n".join(profile_parts),
                      tools=[_flatten_tool(t) for t in (tools or [])])
