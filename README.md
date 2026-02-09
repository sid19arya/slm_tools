# slm_tools

A thin, model-agnostic Python library to add **tool-calling** and **skills** to any text-generation model (especially small or open-source models).

## Install

```bash
pip install -e .
```

For development (tests):

```bash
pip install -e ".[dev]"
pytest
```

## Features

- **Model wrapper** – Wrap any backend that implements `generate(messages) -> str`.
- **Tools** – Define tools with name, description, parameters, and a callable.
- **Skills** – Bundle instructions and tools; attach a skill to the wrapper for built-in prompting and tool list.
- **Human-in-the-loop** – Optional callback to approve, reject, or edit tool arguments before execution (can be turned off).
- **Run logging** – Optional per-run logs in a `.log` folder: one UUID per agent loop, with exact LLM prompts, turns, tool calls, HITL decisions, and tool results.

## Quick usage

### 1. Define a backend

Your backend can be any object with a `generate(messages)` method, or a callable with that signature. Messages are `list[dict]` with `"role"` and `"content"` (e.g. `{"role": "user", "content": "Hello"}`).

```python
class MockBackend:
    def generate(self, messages):
        return "Hello back!"
```

### 2. Define tools

```python
from slm_tools import Tool, tool

# Class-based
def echo_impl(text: str):
    return text

echo_tool = Tool(
    name="echo",
    description="Echo the given text.",
    parameters={"text": "string"},
    fn=echo_impl,
)

# Or decorator
@tool("add", "Add two numbers.", {"a": "number", "b": "number"})
def add(a: int, b: int):
    return a + b
```

### 3. Run with the wrapper

```python
from slm_tools import ModelWrapper

model = ModelWrapper(MockBackend(), tools=[echo_tool])
print(model.run("Say hi"))  # Hello back!
```

### 4. Tool-calling format

The model must respond with **JSON only** (no other text). The response is a single JSON object with optional keys:

- **`content`** — plain text to the user (use when not calling a tool or to add a message).
- **`tool_calls`** — array of `{"name": "<tool_name>", "arguments": {...}}` for tool invocations.

Example:

```json
{"content": "I'll echo that.", "tool_calls": [{"name": "echo", "arguments": {"text": "hello"}}]}
```

The wrapper injects the list of tools and this format into the system prompt. One tool call is processed per model turn (the first in `tool_calls` if multiple are given).

### 5. Human-in-the-loop (optional)

```python
def my_callback(tool_name: str, arguments: dict):
    # Return "approve", "reject", or ("edit", new_arguments)
    return "approve"

model = ModelWrapper(
    backend,
    tools=[echo_tool],
    human_in_the_loop=True,
    hitl_callback=my_callback,
)
model.run("Echo 'test'")
```

When disabled (`human_in_the_loop=False`), tool calls are executed immediately.

### 6. Run logging

Pass `log_dir=".log"` (or any path) to write one log file per run, keyed by UUID:

```python
model = ModelWrapper(backend, tools=[...], log_dir=".log")
model.run("Hello")
# Creates .log/<uuid>.log with run_id, RUN START, each TURN (llm_prompt_exact, llm_response, tool_call, hitl_decision, tool_result), RUN END.
```

Leave `log_dir=None` (default) to disable logging. Log files use emojis for quick scanning: 🚀 run start, 🔄 turn, 📤 prompt, 🤖 LLM response, 🔧 tool call, 👤 HITL decision, 📋 tool result, 🏁 run end.

### 7. Interactive example (task + HITL in terminal, tools in code)

See [examples/interactive_cli.py](examples/interactive_cli.py): tool stubs (e.g. `add`) are defined in code—edit the file to add more—while the user task and human-in-the-loop are prompted in the terminal. Run it with:

```bash
python examples/interactive_cli.py
```

You’ll be asked for a task and whether to use HITL; each tool call then prompts Approve (a), Reject (r), or Edit (e) in the terminal. With `OPENAI_API_KEY` set, the example uses the OpenAI API as the model (our own prompt/parse tool-calling, not OpenAI’s native tools). Install with `pip install openai` or `pip install -e ".[openai]"`.

### 8. Skills

```python
from slm_tools import Skill

skill = Skill(
    name="math",
    instructions="You are a math assistant. Use the tools to compute.",
    tools=[add],
)
model = ModelWrapper(backend, skill=skill)
```

## Project layout

- `src/slm_tools/` – library
- `examples/` – example scripts
- `tests/` – tests

## License

MIT. See [LICENSE](LICENSE).

## Next features in line

- Multiple tool calls in one go
- CLI [The stub is incorrect - some logical issue]
- Database of tools and skills as a launching pad
- test with actual slm 
