"""Turn the model's raw text into a tool call.

Two questions, answered separately:
- ok:     is there a well-formed tool call anywhere in the text?   (lenient: fences, prose, tags allowed)
- strict: is the reply EXACTLY one JSON tool call and nothing else? (earns the format reward)

Rules:
- Malformed JSON is never repaired (no fixing trailing commas or single quotes).
- If several tool calls appear, the FIRST one counts (a model can't hedge with many answers).
- Never raises; bad input gives ok=False with an error message.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

MAX_CHARS = 20_000  # longer replies are garbage; also bounds parsing time

_DECODER = json.JSONDecoder()


@dataclass(frozen=True)
class ParseResult:
    ok: bool
    tool: str | None = None
    args: dict = field(default_factory=dict)
    strict: bool = False
    n_calls: int = 0
    error: str | None = None


def _shape_error(obj: object) -> str | None:
    """None if obj looks like {"tool": "<str>", "args": {...}}, else why not."""
    if not isinstance(obj, dict):
        return "tool call must be a JSON object"
    if "tool" not in obj:
        return "missing 'tool' key"
    if not isinstance(obj["tool"], str):
        return "'tool' must be a string"
    if "args" not in obj:
        return "missing 'args' key"
    if not isinstance(obj["args"], dict):
        return "'args' must be a JSON object"
    return None


def _find_calls(text: str) -> list[dict]:
    """All well-formed tool-call objects in the text, in order (non-overlapping)."""
    calls = []
    i = 0
    while (i := text.find("{", i)) != -1:
        try:
            obj, end = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if _shape_error(obj) is None:
            calls.append(obj)
            i = end  # skip past this call (don't count braces inside its args)
        else:
            i += 1   # some other JSON (e.g. {"step": 1}); a call might be nested inside, keep looking
    return calls


def parse_tool_call(text: object) -> ParseResult:
    if not isinstance(text, str):
        return ParseResult(ok=False, error="model output is not text")
    if len(text) > MAX_CHARS:
        return ParseResult(ok=False, error=f"reply longer than {MAX_CHARS} characters")

    # Strict: the whole reply (ignoring outer whitespace) is exactly one tool call.
    strict = False
    stripped = text.strip()
    try:
        whole = json.loads(stripped)
        strict = _shape_error(whole) is None
    except json.JSONDecodeError:
        pass

    calls = _find_calls(text)
    if not calls:
        reason = "no valid JSON tool call found"
        try:
            reason = _shape_error(json.loads(stripped)) or reason
        except json.JSONDecodeError:
            pass
        return ParseResult(ok=False, error=reason)

    first = calls[0]
    return ParseResult(
        ok=True,
        tool=first["tool"],
        args=first["args"],
        strict=strict and len(calls) == 1,
        n_calls=len(calls),
    )


def extract_final_sql(text: object) -> str | None:
    """The SQL from a final_answer call, or None if there isn't a usable one."""
    p = parse_tool_call(text)
    if p.ok and p.tool == "final_answer" and isinstance(p.args.get("sql"), str):
        return p.args["sql"]
    return None
