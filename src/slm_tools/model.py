"""Model wrapper: backend, tools/skills, HITL, run."""

from pathlib import Path
from typing import Any, Callable

from slm_tools.loop import build_system_prompt, run_loop
from slm_tools.skills import Skill
from slm_tools.tools import Tool


def _default_generate(messages: list[dict[str, str]]) -> str:
    """Used when backend is a raw callable."""
    raise NotImplementedError("backend must implement generate(messages) -> str")


class ModelWrapper:
    """
    Wraps any text-generation backend with tool-calling and optional human-in-the-loop.
    Backend must provide generate(messages: list[dict]) -> str (or be a callable with that signature).
    """

    def __init__(
        self,
        backend: Any,
        *,
        tools: list[Tool] | None = None,
        skill: Skill | None = None,
        system_prompt: str = "",
        human_in_the_loop: bool = False,
        hitl_callback: Callable[[str, dict[str, Any]], Any] | None = None,
        max_turns: int = 10,
        log_dir: str | Path | None = None,
    ):
        self.backend = backend
        self._generate = getattr(backend, "generate", None)
        if self._generate is None and callable(backend):
            self._generate = backend
        if self._generate is None:
            self._generate = _default_generate

        if skill is not None:
            self._tools = skill.tools
            self._skill_instructions = skill.instructions
        else:
            self._tools = list(tools or [])
            self._skill_instructions = ""

        self._system_prompt = system_prompt
        self.human_in_the_loop = human_in_the_loop
        self.hitl_callback = hitl_callback
        self.max_turns = max_turns
        self.log_dir = log_dir

    def run(self, prompt: str) -> str:
        """Run one turn: append user prompt, run the tool loop, return final assistant text."""
        system = build_system_prompt(
            self._tools,
            skill_instructions=self._skill_instructions,
            extra_system_prompt=self._system_prompt,
        )
        return run_loop(
            self._generate,
            self._tools,
            prompt,
            system,
            human_in_the_loop=self.human_in_the_loop,
            hitl_callback=self.hitl_callback,
            max_turns=self.max_turns,
            log_dir=self.log_dir,
        )
