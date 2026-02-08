"""Tests for run logging (.log folder, UUID, turns, exact prompt)."""

import shutil
from pathlib import Path

import pytest

from slm_tools import ModelWrapper, RunLogger, Tool

# Use a dir under tests/ so sandbox allows writes
TEST_LOG_BASE = Path(__file__).resolve().parent / "test_log_output"


def _clean_test_log():
    if TEST_LOG_BASE.exists():
        shutil.rmtree(TEST_LOG_BASE, ignore_errors=True)


@pytest.fixture(autouse=True)
def clean_log_dir():
    _clean_test_log()
    yield
    _clean_test_log()


def test_run_logger_creates_log_dir_and_uuid_file():
    log_dir = TEST_LOG_BASE / "run1"
    logger = RunLogger(log_dir)
    logger.log_run_start("user prompt", "system prompt")
    logger.log_turn(1, [{"role": "user", "content": "hi"}], "hello", tool_call=None)
    logger.log_run_end("hello")
    logger.close()

    assert log_dir.exists()
    files = list(log_dir.glob("*.log"))
    assert len(files) == 1
    content = files[0].read_text(encoding="utf-8")
    assert "run_id=" in content
    assert content.startswith("run_id=")
    assert "=== RUN START ===" in content
    assert "user prompt" in content
    assert "system prompt" in content
    assert "=== TURN 1 ===" in content
    assert "llm_prompt_exact" in content
    assert "hi" in content
    assert "hello" in content
    assert "=== RUN END ===" in content


def test_run_logger_exact_messages_json():
    log_dir = TEST_LOG_BASE / "run2"
    logger = RunLogger(log_dir)
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Say 1+1"},
    ]
    logger.log_turn(1, messages, "2", tool_call={"name": "add", "arguments": {"a": 1, "b": 1}})
    logger.close()

    content = (next(log_dir.glob("*.log"))).read_text(encoding="utf-8")
    assert "llm_prompt_exact" in content
    assert '"role": "system"' in content
    assert '"content": "You are helpful."' in content
    assert '"role": "user"' in content
    assert '"content": "Say 1+1"' in content
    assert "tool_call" in content
    assert '"name": "add"' in content
    assert '"arguments"' in content


def test_model_wrapper_with_log_dir_writes_log():
    log_dir = TEST_LOG_BASE / "run3"

    def generate(messages):
        return "Final answer."

    model = ModelWrapper(generate, tools=[], log_dir=log_dir)
    model.run("Hello")

    assert log_dir.exists()
    files = list(log_dir.glob("*.log"))
    assert len(files) == 1
    content = files[0].read_text(encoding="utf-8")
    assert "run_id=" in content
    assert "Hello" in content
    assert "Final answer." in content


def test_model_wrapper_log_dir_none_does_not_create_log():
    log_dir = TEST_LOG_BASE / "run4"

    def generate(messages):
        return "Done."

    model = ModelWrapper(generate, tools=[], log_dir=None)
    model.run("Hi")

    assert not log_dir.exists()
