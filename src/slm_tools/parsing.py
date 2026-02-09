"""Parse model output: JSON-only format with optional content and tool_calls."""

import json
from typing import Literal, TypedDict


# Instruction for the agent: respond with JSON only.
AGENT_RESPONSE_FORMAT_INSTRUCTION = (
    "You must respond with valid JSON only, no other text. "
    "Use a single JSON object with optional keys:\n"
    '- "content": string — plain text to the user (use when not calling a tool or to add a message).\n'
    '- "tool_calls": array of { "name": string, "arguments": object } — tool invocations (one or more).\n'
    "Example: {\"content\": \"Hello\", \"tool_calls\": [{\"name\": \"echo\", \"arguments\": {\"text\": \"hi\"}}]}"
)

# Backward compatibility alias.
TOOL_CALL_FORMAT_INSTRUCTION = AGENT_RESPONSE_FORMAT_INSTRUCTION


class ToolCall(TypedDict):
    """Parsed tool call: name and arguments."""

    name: str
    arguments: dict


class ParsedResponse(TypedDict, total=False):
    """Parsed agent response: optional content and optional tool_calls."""

    content: str
    tool_calls: list[ToolCall]


def _normalize_tool_call(raw: object) -> ToolCall | None:
    """Validate and return a single ToolCall from raw dict, else None."""
    if not isinstance(raw, dict):
        return None
    name = raw.get("name")
    arguments = raw.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return ToolCall(name=name, arguments=arguments)


def parse_response(text: str) -> ParsedResponse:
    """
    Parse agent output as JSON. Expects an object with optional "content" and "tool_calls".

    - If parsing fails, returns {"content": text, "tool_calls": []} so the output is treated as final text.
    - "content" is normalized to str or omitted if missing/empty.
    - "tool_calls" is normalized to a list of ToolCall; invalid entries are skipped.
    """
    text = (text or "").strip()
    if not text:
        return ParsedResponse(content="", tool_calls=[])

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return ParsedResponse(content=text, tool_calls=[])

    if not isinstance(data, dict):
        return ParsedResponse(content=text, tool_calls=[])

    result: ParsedResponse = {}

    content = data.get("content")
    if content is not None:
        result["content"] = str(content)

    raw_calls = data.get("tool_calls")
    if isinstance(raw_calls, list):
        tool_calls = []
        for item in raw_calls:
            tc = _normalize_tool_call(item)
            if tc is not None:
                tool_calls.append(tc)
        if tool_calls:
            result["tool_calls"] = tool_calls

    return result


def parse_tool_call(text: str) -> Literal[False] | ToolCall:
    """
    Parse agent response and return the first tool call if any, else False.

    Kept for backward compatibility. Prefer parse_response() for full content + tool_calls.
    """
    parsed = parse_response(text)
    tool_calls = parsed.get("tool_calls") or []
    if not tool_calls:
        return False
    return tool_calls[0]
