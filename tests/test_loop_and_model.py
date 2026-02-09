"""Tests for run loop and ModelWrapper (tool execution, HITL)."""

import json
from slm_tools import ModelWrapper, Tool


def test_run_loop_executes_tool():
    call_log = []

    def generate(messages):
        call_log.append(len(messages))
        if len(messages) == 2:
            return json.dumps({"tool_calls": [{"name": "echo", "arguments": {"text": "hi"}}]})
        if len(messages) >= 3 and "Tool result:" in messages[-1].get("content", ""):
            return json.dumps({"content": "Done."})
        return json.dumps({"content": "?"})

    echo = Tool("echo", "Echo", {"text": "str"}, fn=lambda text: text)
    model = ModelWrapper(generate, tools=[echo])
    result = model.run("Say hi")
    assert result == "Done."
    assert len(call_log) >= 2


def test_hitl_reject_returns_model_output():
    def generate(messages):
        return json.dumps({"tool_calls": [{"name": "danger", "arguments": {}}]})

    danger = Tool("danger", "Danger", {}, fn=lambda: "no")
    approved = []

    def hitl(name, args):
        approved.append((name, args))
        return "reject"

    model = ModelWrapper(
        generate,
        tools=[danger],
        human_in_the_loop=True,
        hitl_callback=hitl,
    )
    result = model.run("Do danger")
    assert "danger" in result  # final response is the JSON (contains tool_calls / name)
    assert len(approved) == 1
    assert approved[0][0] == "danger"


def test_hitl_approve_executes():
    def generate(messages):
        if len(messages) == 2:
            return json.dumps({"tool_calls": [{"name": "add", "arguments": {"a": 1, "b": 2}}]})
        return json.dumps({"content": "Sum is 3."})

    add = Tool("add", "Add", {"a": "int", "b": "int"}, fn=lambda a, b: a + b)
    model = ModelWrapper(
        generate,
        tools=[add],
        human_in_the_loop=True,
        hitl_callback=lambda n, a: "approve",
    )
    result = model.run("Add 1 and 2")
    assert result == "Sum is 3."
