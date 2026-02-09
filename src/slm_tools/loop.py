"""Run loop: build prompt, generate, parse, HITL, execute, append."""

from pathlib import Path
from typing import Any, Callable, Literal

from slm_tools.parsing import TOOL_CALL_FORMAT_INSTRUCTION, parse_response
from slm_tools.run_logger import RunLogger
from slm_tools.tools import Tool

# Human-in-the-loop callback result: approve, reject, or edit with new arguments
HitlResult = Literal["approve", "reject"] | tuple[Literal["edit"], dict[str, Any]]


def build_system_prompt(
    tools: list[Tool],
    skill_instructions: str = "",
    extra_system_prompt: str = "",
) -> str:
    """Build the system prompt: optional skill/extra text, tool list, and format instruction."""
    parts = []
    if extra_system_prompt:
        parts.append(extra_system_prompt.strip())
    if skill_instructions:
        parts.append(skill_instructions.strip())
    parts.append("Available tools:")
    for t in tools:
        parts.append(t.to_prompt_text())
    parts.append(TOOL_CALL_FORMAT_INSTRUCTION)
    return "\n\n".join(parts)


def run_loop(
    generate: Callable[[list[dict[str, str]]], str],
    tools: list[Tool],
    initial_user_content: str,
    system_prompt: str,
    *,
    human_in_the_loop: bool = False,
    hitl_callback: Callable[[str, dict[str, Any]], HitlResult] | None = None,
    max_turns: int = 10,
    log_dir: str | Path | None = None,
) -> str:
    """
    Run the model in a loop: generate, parse for tool call, optionally HITL, execute, repeat.
    Returns the final assistant text. On reject, returns the model's last output and stops.
    If log_dir is set, creates a .log folder and writes a UUID-keyed log file with turns and exact prompts.
    """
    tool_by_name = {t.name: t for t in tools}
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": initial_user_content},
    ]
    last_response = ""

    logger: RunLogger | None = None
    if log_dir is not None:
        logger = RunLogger(log_dir)
        logger.log_run_start(initial_user_content, system_prompt)

    try:
        for turn in range(1, max_turns + 1):
            prompt_sent = list(messages)
            response = generate(messages)
            last_response = response
            messages.append({"role": "assistant", "content": response})

            parsed = parse_response(response)
            tool_calls = parsed.get("tool_calls") or []
            if not tool_calls:
                final_text = parsed.get("content")
                if final_text is None:
                    final_text = response
                if logger is not None:
                    logger.log_turn(turn, prompt_sent, response)
                    logger.log_run_end(final_text)
                return final_text

            # One tool call per turn: use the first
            parsed_tool = tool_calls[0]
            name = parsed_tool["name"]
            arguments = parsed_tool["arguments"]
            hitl_decision: HitlResult | None = None

            if name not in tool_by_name:
                if logger is not None:
                    logger.log_turn(
                        turn,
                        prompt_sent,
                        response,
                        tool_call=dict(parsed_tool),
                        tool_result=f"Tool '{name}' is not available.",
                    )
                messages.append(
                    {
                        "role": "user",
                        "content": f"Tool '{name}' is not available. Available tools: {list(tool_by_name.keys())}.",
                    }
                )
                continue

            if human_in_the_loop and hitl_callback:
                decision = hitl_callback(name, arguments)
                hitl_decision = decision
                if decision == "reject":
                    if logger is not None:
                        logger.log_turn(turn, prompt_sent, response, tool_call=dict(parsed_tool), hitl_decision=decision)
                        logger.log_run_end(response)
                    return response
                if isinstance(decision, tuple) and decision[0] == "edit":
                    arguments = decision[1]

            try:
                result = tool_by_name[name].execute(arguments)
            except Exception as e:
                result = f"Error: {e!s}"
            result_str = str(result) if result is not None else ""
            messages.append({"role": "user", "content": f"Tool result: {result_str}"})

            if logger is not None:
                logger.log_turn(
                    turn,
                    prompt_sent,
                    response,
                    tool_call=dict(parsed_tool),
                    hitl_decision=hitl_decision,
                    tool_result=result_str,
                )

        if logger is not None:
            logger.log_run_end(last_response)
        return last_response
    finally:
        if logger is not None:
            logger.close()
