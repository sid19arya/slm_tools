"""Tests for Tool class."""

from slm_tools import Tool, tool


def test_tool_execute():
    t = Tool("add", "Add numbers", {"a": "int", "b": "int"}, fn=lambda a, b: a + b)
    assert t.execute({"a": 2, "b": 3}) == 5


def test_tool_to_prompt_text():
    t = Tool("echo", "Echo text", {"text": "string"}, fn=lambda text: text)
    prompt = t.to_prompt_text()
    assert "echo" in prompt
    assert "Echo text" in prompt
    assert "text" in prompt


def test_tool_decorator():
    @tool("double", "Double a number", {"x": "number"})
    def double(x: int):
        return x * 2

    assert double.name == "double"
    assert double.execute({"x": 5}) == 10


def test_skill():
    from slm_tools import Skill

    add = Tool("add", "Add", {"a": "int", "b": "int"}, fn=lambda a, b: a + b)
    skill = Skill("math", "You are a math assistant.", [add])
    assert skill.name == "math"
    assert skill.instructions == "You are a math assistant."
    assert len(skill.tools) == 1
    assert skill.tools[0].name == "add"
