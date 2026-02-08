"""Tests for tool-call parsing."""

import pytest
from slm_tools import parse_tool_call


def test_no_tool_call():
    assert parse_tool_call("Just some text.") is False
    assert parse_tool_call("") is False


def test_valid_tool_call():
    result = parse_tool_call('Hello <tool_call>{"name": "echo", "arguments": {"text": "hi"}}</tool_call>')
    assert result is not False
    assert result["name"] == "echo"
    assert result["arguments"] == {"text": "hi"}


def test_tool_call_only():
    result = parse_tool_call('<tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>')
    assert result is not False
    assert result["name"] == "add"
    assert result["arguments"] == {"a": 1, "b": 2}


def test_invalid_json_returns_false():
    assert parse_tool_call("<tool_call>not json</tool_call>") is False


def test_missing_name_or_arguments_returns_false():
    assert parse_tool_call('<tool_call>{"name": "x"}</tool_call>') is False
    assert parse_tool_call('<tool_call>{"arguments": {}}</tool_call>') is False
