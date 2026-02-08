"""slm_tools: a thin library to add tool-calling and skills to any text model."""

from slm_tools.model import ModelWrapper
from slm_tools.parsing import (
    TOOL_CALL_END,
    TOOL_CALL_FORMAT_INSTRUCTION,
    TOOL_CALL_START,
    ToolCall,
    parse_tool_call,
)
from slm_tools.run_logger import RunLogger
from slm_tools.skills import Skill
from slm_tools.tools import Tool, tool

__all__ = [
    "ModelWrapper",
    "Skill",
    "Tool",
    "ToolCall",
    "tool",
    "parse_tool_call",
    "TOOL_CALL_START",
    "TOOL_CALL_END",
    "TOOL_CALL_FORMAT_INSTRUCTION",
    "RunLogger",
]
