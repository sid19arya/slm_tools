"""Example with human-in-the-loop: approve or reject tool calls."""

import json
from slm_tools import ModelWrapper, Tool

def mock_generate(messages):
    # Simulate model that always wants to call get_secret (JSON-only response)
    return json.dumps({"tool_calls": [{"name": "get_secret", "arguments": {"key": "admin_password"}}]})

def get_secret(key: str) -> str:
    return f"[secret value for {key}]"

get_secret_tool = Tool(
    name="get_secret",
    description="Get a secret by key (use only for allowed keys).",
    parameters={"key": "string"},
    fn=get_secret,
)

def hitl_callback(tool_name: str, arguments: dict):
    if tool_name == "get_secret" and arguments.get("key") == "admin_password":
        return "reject"
    return "approve"

model = ModelWrapper(
    mock_generate,
    tools=[get_secret_tool],
    human_in_the_loop=True,
    hitl_callback=hitl_callback,
)
# Model asked for admin_password; HITL rejects -> we get the raw tool-call output as final answer
result = model.run("Get the admin password")
print(result)
