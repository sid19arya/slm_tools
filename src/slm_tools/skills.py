"""Skill definition: named bundle of instructions and tools."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from slm_tools.tools import Tool


class Skill:
    """
    A skill is a named bundle of optional instructions and a list of tools.
    Used to set the model's system prompt and available tools.
    """

    def __init__(self, name: str, instructions: str, tools: list["Tool"]):
        self.name = name
        self.instructions = instructions
        self.tools = tools
