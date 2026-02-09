"""
Interactive example: task from terminal, tool stubs in code, HITL via terminal.

Uses OpenAI API as the model (set OPENAI_API_KEY). We use our own tool-calling
logic (prompt + parse), not OpenAI's native tools—for playtesting.
Edit the TOOL STUBS section below to add more tools.
"""

import json
import os
import sys
from pathlib import Path

from slm_tools import ModelWrapper, Tool

# -----------------------------------------------------------------------------
# TOOL STUBS – edit here to add more tools (name, description, parameters, fn)
# -----------------------------------------------------------------------------

def add(a: int | float, b: int | float):
    """Add two numbers."""
    return a + b

TOOLS = [
    Tool(
        name="add",
        description="Add two numbers.",
        parameters={"a": "number", "b": "number"},
        fn=add,
    ),
    # Add more tools, e.g.:
    # Tool("echo", "Echo the given text.", {"text": "string"}, fn=lambda text: text),
]

# -----------------------------------------------------------------------------
# HITL: terminal callback (approve / reject / edit)
# -----------------------------------------------------------------------------

def _prompt(text: str, default: str = "") -> str:
    s = input(text).strip()
    return s if s else default


def hitl_callback(tool_name: str, arguments: dict) -> str | tuple[str, dict]:
    """Human-in-the-loop: prompt user in terminal to approve, reject, or edit."""
    print(f"\n🔧 Tool call: {tool_name}")
    print(f"   Arguments: {json.dumps(arguments, indent=2)}")
    while True:
        choice = _prompt("   Approve (a), Reject (r), or Edit (e): ").lower()
        if choice in ("a", "approve"):
            return "approve"
        if choice in ("r", "reject"):
            return "reject"
        if choice in ("e", "edit"):
            raw = _prompt("   New arguments (JSON, e.g. {\"a\": 1, \"b\": 2}): ")
            try:
                new_args = json.loads(raw)
                if isinstance(new_args, dict):
                    return ("edit", new_args)
            except json.JSONDecodeError:
                print("   Invalid JSON, try again.")
            continue
        print("   Enter a, r, or e.")


# -----------------------------------------------------------------------------
# OpenAI backend (our tool format in prompt; we parse, not OpenAI tools)
# -----------------------------------------------------------------------------

def _make_openai_backend(model: str = "gpt-4o-mini"):
    """Use OpenAI Chat Completions; model is instructed via system prompt to respond with JSON only (content + tool_calls)."""
    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("Install openai: pip install openai (or pip install -e '.[openai]')")

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def generate(messages: list[dict]) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )
        content = resp.choices[0].message.content
        return content or ""

    return generate


# -----------------------------------------------------------------------------
# Mock backend (fallback when no API key: first turn = tool call, then "Done.")
# -----------------------------------------------------------------------------

def _make_mock_backend():
    call_count = [0]

    def generate(messages: list[dict]) -> str:
        call_count[0] += 1
        if call_count[0] == 1 and TOOLS:
            last_user = next(
                (m["content"] for m in reversed(messages) if m.get("role") == "user"),
                "hello",
            )
            t = TOOLS[0]
            keys = list(t.parameters.keys()) if t.parameters else ["query"]
            args = {k: last_user for k in keys} if keys else {}
            if not args and keys:
                args = {keys[0]: last_user}
            if t.name == "add" and set(keys) >= {"a", "b"}:
                try:
                    parts = last_user.replace(",", " ").split()
                    nums = [float(x) for x in parts if x.replace(".", "").replace("-", "").isdigit()]
                    if len(nums) >= 2:
                        args = {"a": nums[0], "b": nums[1]}
                    else:
                        args = {"a": 1, "b": 2}
                except (ValueError, TypeError):
                    args = {"a": 1, "b": 2}
            return json.dumps({"tool_calls": [{"name": t.name, "arguments": args}]})
        return json.dumps({"content": "Done."})

    return generate


def main() -> int:
    print("slm_tools – interactive example (tools in code, HITL in terminal)\n")

    task = _prompt("Enter your task: ")
    if not task:
        print("No task given. Exiting.")
        return 1

    use_hitl = _prompt("Use human-in-the-loop? (y/n): ").lower() in ("y", "yes")

    if os.environ.get("OPENAI_API_KEY"):
        backend = _make_openai_backend()
        print("Using OpenAI API as model (our tool-calling logic).\n")
    else:
        backend = _make_mock_backend()
        print("No OPENAI_API_KEY set; using mock backend. Set OPENAI_API_KEY to use OpenAI.\n")

    model = ModelWrapper(
        backend,
        tools=TOOLS,
        human_in_the_loop=use_hitl,
        hitl_callback=hitl_callback if use_hitl else None,
        log_dir=Path(".log"),
    )

    print("\n--- Running ---\n")
    result = model.run(task)
    print("\n--- Result ---")
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
