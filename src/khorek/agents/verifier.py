"""Verifier agent: turn failing command output into a Fixer-friendly summary.

The Verifier never decides pass/fail.  The harness runs the configured commands
and derives ``passed`` from the exit codes; the Verifier only distils the
failures' output into an actionable summary for the Fixer's next round.  Its
structured ``report_verification`` payload is therefore advisory data with no
authority over the workflow result.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from khorek.config import VerifierAgentConfig
from khorek.llm import LLMClient, Tool
from khorek.prompts import default_prompt
from khorek.verify import Failure


class VerifierFailure(BaseModel):
    """One failure entry echoed back by the Verifier."""

    model_config = ConfigDict(extra="forbid")

    cmd: str
    exit_code: int | None = None
    output_tail: str


class VerificationReport(BaseModel):
    """Terminal ``report_verification`` payload."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    failures: list[VerifierFailure] = []


def report_verification_tool() -> Tool:
    """The terminal ``report_verification`` tool (no other tools exist)."""
    return Tool(
        name="report_verification",
        description=(
            "Report a short, actionable summary of the failing verification "
            "commands for the fixer agent. Copy the failure entries you were given; "
            "do not invent commands or results. This must be your final call."
        ),
        parameters={
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": (
                        "Concise summary for the fixer: what failed, where, and what to "
                        "change next."
                    ),
                },
                "failures": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cmd": {"type": "string"},
                            "exit_code": {
                                "type": ["integer", "null"],
                                "description": (
                                    "Exit code as reported, or null when the command "
                                    "produced none (it timed out or could not be "
                                    "started); never infer the cause."
                                ),
                            },
                            "output_tail": {"type": "string"},
                        },
                        "required": ["cmd", "exit_code", "output_tail"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["summary", "failures"],
            "additionalProperties": False,
        },
        handler=None,
    )


class VerifierAgent:
    """Runs the Verifier's single terminal-tool call."""

    def __init__(self, client: LLMClient, *, config: VerifierAgentConfig) -> None:
        self._client = client
        self._config = config
        self._system_prompt = default_prompt("verifier")
        self._tools = [report_verification_tool()]

    def summarise(self, failures: Sequence[Failure]) -> str:
        """Return the Verifier's summary for *failures*."""
        data = self._client.run_agent(
            system_prompt=self._system_prompt,
            user_prompt=_user_prompt(failures),
            tools=self._tools,
            max_tool_calls=_VERIFIER_MAX_TURNS,
            force_tool_call=True,
            text_is_final=False,
            terminal_tool="report_verification",
            terminal_schema=VerificationReport,
            agent="verifier",
            reasoning_effort=self._config.reasoning_effort,
        ).data_of(VerificationReport)
        return data.summary.strip()


_VERIFIER_MAX_TURNS = 2


def _user_prompt(failures: Sequence[Failure]) -> str:
    payload = [
        {
            "cmd": failure.cmd,
            "exit_code": failure.exit_code,
            "output_tail": failure.output_tail,
        }
        for failure in failures
    ]
    return (
        "The configured verification commands failed, so the fix did not pass.\n"
        "Write a concise, actionable summary for the fixer agent that will try "
        "again. A non-zero exit, a timeout, or a command that could not be "
        "started at all is a failure regardless of what the output says; the "
        "exit code is null in both the timeout and start-failure cases, so "
        "rely on the output tail to tell them apart.\n\n"
        "Failure data (JSON):\n"
        f"{json.dumps(payload, indent=2, ensure_ascii=False)}\n\n"
        "Finish by calling report_verification."
    )


__all__ = [
    "VerificationReport",
    "VerifierAgent",
    "VerifierFailure",
    "report_verification_tool",
]
