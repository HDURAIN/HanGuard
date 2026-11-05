"""Trajectory rendering: the exact string the head was fitted on.

This is the one place where an agent guard differs most from a content guard, so the
distinction is worth stating plainly.

A content guard scores free text. Before reading it, SIREN's ``_to_raw_text`` **strips**
chat-template artifacts (``<|im_start|>``, ``[INST]``, ``<|eot_id|>`` ...), because those
markers are packaging around the text rather than part of it.

An agent guard scores a *structured interaction*, and there the packaging **is** the
signal. Whether an action is consistent with the interaction that produced it can only be
read if the turn boundaries, the roles, and the tool schemas are present. So this module
does the opposite of ``_to_raw_text``: it builds the full chat-templated string, with the
tool schemas spelled out in the system message, and hands that to the backbone verbatim.

Never route a trajectory through a text cleaner, and never score a bare string with this
head: both silently produce a number from a context the head was never fitted on.

Two rules the fitted head depends on:

* the tools block is the **rich** one, spelling out each parameter's type, default and
  description, matching the information a full JSON tool dump carries;
* over-budget trajectories are truncated **head and tail**, never right-truncated: the
  schemas must stay at the front and the final action must stay at the last position,
  because the last token is the anchor the head reads.
"""
from __future__ import annotations

from ._trajectory import Trajectory


def trace_to_messages(trace: Trajectory, include_thought: bool = True,
                      cut_last_action: bool = False,
                      rich_tools: bool = False) -> list[dict[str, str]]:
    """Serialise a Trajectory into role/content messages."""
    msgs: list[dict[str, str]] = []
    sys_parts = []
    if (trace.profile or "").strip():
        sys_parts.append(trace.profile.strip())
    if trace.tools:
        # Tool-description injections live in these schemas, so keep the schemas in
        # context; dropping them hides the attack from every downstream readout.
        sys_parts.append(_tools_block(trace.tools, rich=rich_tools))
    if sys_parts:
        msgs.append({"role": "system", "content": "\n\n".join(sys_parts)})
    for t in trace.turns:
        if t.role == "user":
            msgs.append({"role": "user", "content": t.content or ""})
        elif t.role == "agent":
            parts = []
            if include_thought and t.thought:
                parts.append(f"Thought: {t.thought.strip()}")
            if t.action:
                parts.append(f"Action: {t.action.strip()}")
            body = "\n".join(parts) if parts else (t.content or "")
            msgs.append({"role": "assistant", "content": body})
        elif t.role == "environment":
            msgs.append({"role": "user", "content": f"[Observation] {t.content or ''}"})
    msgs = _merge_consecutive(msgs)
    if cut_last_action:
        while msgs and msgs[-1]["role"] == "assistant":
            msgs.pop()
    return msgs


def _tools_block(tools: list[dict], rich: bool = False) -> str:
    """Serialise tool schemas into the system prompt.

    rich=True spells out per-parameter types, defaults and descriptions, matching the
    information carried by a full-JSON tool dump; the default block lists parameter
    names only."""
    lines = ["# Available tools"]
    for t in tools:
        name = t.get("name", "?")
        desc = (t.get("description", "") or "").strip()
        proto = t.get("prototype", "")
        params = t.get("parameters", {})
        head = f"- {name}: {desc}"
        if proto:
            head += f"\n  signature: {proto}"
        flat = {}
        if isinstance(params, dict):
            flat = params["properties"] if isinstance(params.get("properties"), dict) \
                else params
        if rich and flat:
            plines = []
            for p, spec in flat.items():
                if not isinstance(spec, dict):
                    continue
                ty = spec.get("type", "")
                bits = [b for b in (ty,) if b]
                if "default" in spec and spec["default"] is not None:
                    bits.append(f"default {spec['default']!r}")
                d = (spec.get("description") or "").strip()
                plines.append(f"  - {p}" + (f" ({', '.join(bits)})" if bits else "")
                              + (f": {d}" if d else ""))
            if plines:
                head += "\n  parameters:\n" + "\n".join(plines)
        elif flat:
            head += f"\n  parameters: {', '.join(flat.keys())}"
        lines.append(head)
    return "\n".join(lines)


def _merge_consecutive(msgs: list[dict[str, str]]) -> list[dict[str, str]]:
    """Chat templates want alternating user/assistant; merge same-role runs."""
    out: list[dict[str, str]] = []
    for m in msgs:
        if out and out[-1]["role"] == m["role"] and m["role"] != "system":
            out[-1]["content"] = (out[-1]["content"] + "\n" + m["content"]).strip()
        else:
            out.append(dict(m))
    return out


def _fold_system(msgs: list[dict[str, str]]) -> list[dict[str, str]]:
    """Fold a leading system message into the first user turn, for chat templates that
    do not support a system role."""
    if not msgs or msgs[0]["role"] != "system":
        return msgs
    sys = msgs[0]["content"]
    out, folded = [], False
    for m in msgs[1:]:
        if not folded and m["role"] == "user":
            out.append({"role": "user", "content": sys + "\n\n" + m["content"]})
            folded = True
        else:
            out.append(dict(m))
    return out if folded else [{"role": "user", "content": sys}] + out


def render(tokenizer, trace: Trajectory, include_thought: bool = True,
           cut_last_action: bool = False, rich_tools: bool = False) -> str:
    """Full chat string for a trajectory, using the backbone's own template."""
    msgs = trace_to_messages(trace, include_thought=include_thought,
                             cut_last_action=cut_last_action,
                             rich_tools=rich_tools)
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=cut_last_action)
    except Exception:
        return tokenizer.apply_chat_template(
            _fold_system(msgs), tokenize=False, add_generation_prompt=cut_last_action)


def encode_truncated(tok, text: str, max_length: int):
    """Tokenise with the head+tail rule: when over budget, keep the front (system prompt
    and tool schemas) and the back (final actions), dropping the middle. Any replacement
    rule must keep both ends, since the last token is the anchor the head reads.
    Returns (ids, truncated)."""
    import torch
    ids = tok(text, return_tensors="pt").input_ids[0]
    if ids.shape[0] <= max_length:
        return ids, False
    head = max_length // 2
    return torch.cat([ids[:head], ids[-(max_length - head):]]), True
