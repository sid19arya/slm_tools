"""Per-run logging: .log folder, UUID per agent loop, exact prompts and turns."""

import json
import uuid
from pathlib import Path
from typing import Any


class RunLogger:
    """
    Logs one agent run to a file in log_dir, keyed by a UUID.
    Records turn index, exact LLM messages, response, tool calls, HITL decisions, tool results.
    """

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.run_id = uuid.uuid4().hex
        self._path: Path | None = None
        self._file = None

    def _ensure_open(self) -> Path:
        if self._file is not None:
            return self._path
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._path = self.log_dir / f"{self.run_id}.log"
        self._file = open(self._path, "w", encoding="utf-8")
        self._file.write(f"run_id={self.run_id}\n\n")
        return self._path

    def _write(self, text: str) -> None:
        self._ensure_open()
        self._file.write(text)
        self._file.flush()

    def log_run_start(self, initial_user_content: str, system_prompt: str) -> None:
        """Log the start of a run (user prompt and system prompt)."""
        self._write("🚀 === RUN START ===\n\n")
        self._write("initial_user_content:\n")
        self._write(initial_user_content + "\n\n")
        self._write("system_prompt:\n")
        self._write(system_prompt + "\n\n")

    def log_turn(
        self,
        turn: int,
        messages: list[dict[str, str]],
        response: str,
        tool_call: dict[str, Any] | None = None,
        hitl_decision: str | tuple[str, dict] | None = None,
        tool_result: Any = None,
    ) -> None:
        """Log one turn: exact messages sent to LLM, response, and optional tool call / HITL / result."""
        self._write(f"🔄 === TURN {turn} ===\n\n")
        self._write("📤 llm_prompt_exact (messages):\n")
        self._write(json.dumps(messages, indent=2, ensure_ascii=False) + "\n\n")
        self._write("🤖 llm_response:\n")
        self._write(response + "\n\n")
        if tool_call is not None:
            self._write("🔧 tool_call:\n")
            self._write(json.dumps(tool_call, indent=2, ensure_ascii=False) + "\n\n")
        if hitl_decision is not None:
            self._write("👤 hitl_decision:\n")
            self._write(json.dumps(hitl_decision, indent=2, default=str) + "\n\n")
        if tool_result is not None:
            self._write("📋 tool_result:\n")
            self._write(str(tool_result) + "\n\n")

    def log_run_end(self, final_response: str) -> None:
        """Log the end of the run and the final response."""
        self._write("🏁 === RUN END ===\n\n")
        self._write("final_response:\n")
        self._write(final_response + "\n")

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
