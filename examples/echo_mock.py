"""Minimal example: echo tool + mock model (no real LLM)."""

import json
from slm_tools import ModelWrapper, Tool

# Mock backend that sometimes "calls" the echo tool (responds with JSON only)
def mock_generate(messages):
    last = messages[-1] if messages else {}
    if last.get("role") == "user" and "Tool result:" in last.get("content", ""):
        return json.dumps({"content": "Done. (mock saw tool result and replied.)"})
    for m in reversed(messages):
        if m.get("role") == "user" and "Tool result:" not in m.get("content", ""):
            user = m["content"]
            if "echo" in user.lower() or "repeat" in user.lower():
                return json.dumps({
                    "tool_calls": [{"name": "echo", "arguments": {"text": "Echo: " + user}}]
                })
            return json.dumps({"content": f"I received: {user}"})
    return json.dumps({"content": "I have nothing to say."})

echo_tool = Tool(
    name="echo",
    description="Echo the given text.",
    parameters={"text": "string"},
    fn=lambda text: text,
)

model = ModelWrapper(mock_generate, tools=[echo_tool], log_dir=".log")
print(model.run("Please echo hello world"))
