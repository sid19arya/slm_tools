"""Tool definition: name, description, parameters, and callable."""

from typing import Any, Callable


class Tool:
    """
    A tool the model can call: metadata (name, description, parameters) and a callable.
    """

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        fn: Callable[..., Any],
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.fn = fn

    def to_prompt_text(self) -> str:
        """Render this tool as text for the system prompt (name, description, parameters)."""
        lines = [f"- {self.name}: {self.description}", f"  Parameters: {self.parameters}"]
        return "\n".join(lines)

    def execute(self, arguments: dict[str, Any]) -> Any:
        """Run the tool with the given arguments. Returns the result (will be stringified for the model)."""
        return self.fn(**arguments)


def tool(
    name: str,
    description: str,
    parameters: dict[str, Any] | None = None,
) -> Callable[[Callable[..., Any]], Tool]:
    """Decorator to define a Tool from a function."""

    def decorator(fn: Callable[..., Any]) -> Tool:
        return Tool(
            name=name,
            description=description,
            parameters=parameters or {},
            fn=fn,
        )

    return decorator
