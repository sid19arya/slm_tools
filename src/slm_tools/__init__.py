"""slm_tools: a thin library to add tool-calling and skills to any text model."""

from slm_tools.model import ModelWrapper
from slm_tools.parsing import (
    AGENT_RESPONSE_FORMAT_INSTRUCTION,
    TOOL_CALL_FORMAT_INSTRUCTION,
    ParsedResponse,
    ToolCall,
    parse_response,
    parse_tool_call,
)
from slm_tools.run_logger import RunLogger
from slm_tools.skills import Skill
from slm_tools.tools import Tool, tool

__all__ = [
    "AGENT_RESPONSE_FORMAT_INSTRUCTION",
    "ModelWrapper",
    "ParsedResponse",
    "RunLogger",
    "Skill",
    "TOOL_CALL_FORMAT_INSTRUCTION",
    "Tool",
    "ToolCall",
    "tool",
    "parse_response",
    "parse_tool_call",
]
