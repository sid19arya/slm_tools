"""Tests for JSON-only response parsing (parse_response, parse_tool_call)."""

import json
import pytest
from slm_tools import parse_response, parse_tool_call


# --- parse_response ---

def test_parse_response_empty():
    r = parse_response("")
    assert r.get("content") == ""
    assert r.get("tool_calls") == []


def test_parse_response_content_only():
    r = parse_response('{"content": "Hello"}')
    assert r.get("content") == "Hello"
    assert (r.get("tool_calls") or []) == []


def test_parse_response_tool_calls_only():
    r = parse_response('{"tool_calls": [{"name": "echo", "arguments": {"text": "hi"}}]}')
    assert r.get("content") is None
    assert r.get("tool_calls") == [{"name": "echo", "arguments": {"text": "hi"}}]


def test_parse_response_content_and_tool_calls():
    r = parse_response('{"content": "I will echo.", "tool_calls": [{"name": "echo", "arguments": {"text": "hi"}}]}')
    assert r.get("content") == "I will echo."
    assert r.get("tool_calls") == [{"name": "echo", "arguments": {"text": "hi"}}]


def test_parse_response_invalid_json_returns_content_as_raw():
    raw = "Just some text."
    r = parse_response(raw)
    assert r.get("content") == raw
    assert r.get("tool_calls") == []


def test_parse_response_missing_name_or_arguments_skips_invalid_calls():
    r = parse_response('{"tool_calls": [{"name": "x"}, {"name": "ok", "arguments": {}}]}')
    assert r.get("tool_calls") == [{"name": "ok", "arguments": {}}]


# --- parse_tool_call (backward compat) ---

def test_parse_tool_call_no_tool_call():
    assert parse_tool_call('{"content": "Just some text."}') is False
    assert parse_tool_call("") is False
    assert parse_tool_call("not json at all") is False


def test_parse_tool_call_valid():
    result = parse_tool_call('{"content": "Hi", "tool_calls": [{"name": "echo", "arguments": {"text": "hi"}}]}')
    assert result is not False
    assert result["name"] == "echo"
    assert result["arguments"] == {"text": "hi"}


def test_parse_tool_call_tool_calls_only():
    result = parse_tool_call('{"tool_calls": [{"name": "add", "arguments": {"a": 1, "b": 2}}]}')
    assert result is not False
    assert result["name"] == "add"
    assert result["arguments"] == {"a": 1, "b": 2}


def test_parse_tool_call_returns_first():
    result = parse_tool_call(
        '{"tool_calls": [{"name": "first", "arguments": {}}, {"name": "second", "arguments": {}}]}'
    )
    assert result is not False
    assert result["name"] == "first"
