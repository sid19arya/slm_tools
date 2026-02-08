"""Parse model output for tool calls in a single, simple format."""

import json
from typing import Literal, TypedDict


TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"

TOOL_CALL_FORMAT_INSTRUCTION = (
    "To call a tool, output exactly one block in this format: "
    f"{TOOL_CALL_START}{{\"name\": \"<tool_name>\", \"arguments\": {{...}}}}{TOOL_CALL_END}"
)


class ToolCall(TypedDict):
    """Parsed tool call: name and arguments."""

    name: str
    arguments: dict


def _extract_between_tags(text: str, start_tag: str, end_tag: str) -> str | None:
    """Extract content between first start_tag and matching end_tag."""
    i = text.find(start_tag)
    if i == -1:
        return None
    i += len(start_tag)
    j = text.find(end_tag, i)
    if j == -1:
        return None
    return text[i:j].strip()


def parse_tool_call(text: str) -> Literal[False] | ToolCall:
    """
    Extract at most one tool call from model output.

    Format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    If no valid tool call is found, returns False (meaning treat output as final text).
    """
    content = _extract_between_tags(text, TOOL_CALL_START, TOOL_CALL_END)
    if content is None:
        return False
    try:
        raw = json.loads(content)
        name = raw.get("name")
        arguments = raw.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return False
        return ToolCall(name=name, arguments=arguments)
    except (json.JSONDecodeError, TypeError):
        return False
