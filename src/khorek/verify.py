"""Deterministic verification and fixup command runner.

Pass/fail is never model-decided: the configured commands run in order in the
project root and the exit code decides.  The run stops at the first failure and
the captured output tail is handed to the fixer on the next round.

Commands come from the config (``[[verify]]`` and ``[[fixup]]``) only; the model
can never choose or alter them.

A timed-out command is terminated as a whole process group: ``shell=True``
commands do their real work in child processes (the formatter, the test
runner, ...), and killing only the shell would leave those running — a
mutating fixup could then overwrite restored files or race the next round.
The same applies when the run is interrupted with Ctrl-C: the command's
process group is killed before the interrupt is re-raised.

Output decoding is replacement-tolerant (``errors="replace"``): a command
whose output carries invalid bytes still produces a normal failure or
timeout result, never an escaping ``UnicodeDecodeError``.
"""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from khorek.config import CommandSpec
from khorek.redact import redact_json_text

FAILURE_OUTPUT_TAIL_CHARS = 4000
# Bound on the post-kill wait for a timed-out command's process group to
# finish.  SIGKILL has landed by then, so the wait is only for the pipes to
# reach EOF (every writer exited) and the child to be reaped; a writer that
# escaped the group or is stuck in uninterruptible I/O must not hang the run.
_TERMINATE_WAIT_SECONDS = 5.0


@dataclass(frozen=True)
class Failure:
    """One failed verification or fixup command."""

    cmd: str
    exit_code: int | None
    output_tail: str
    timed_out: bool = False


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of running the configured commands in order."""

    passed: bool
    failures: tuple[Failure, ...] = ()

    @property
    def failure(self) -> Failure | None:
        """The first (and only) failure, if the run failed."""
        return self.failures[0] if self.failures else None


def output_tail(text: str, limit: int = FAILURE_OUTPUT_TAIL_CHARS) -> str:
    """Keep roughly the last *limit* characters of *text*, trimmed."""
    if len(text) <= limit:
        return text.strip()
    return text[-limit:].lstrip("\n").strip()


def run_commands(
    project_root: Path,
    commands: Sequence[CommandSpec],
    *,
    api_key_env: str | None = None,
    api_key: str | None = None,
) -> VerifyResult:
    """Run *commands* in order, stopping at the first failure.

    The environment variable named by *api_key_env* (the configured
    credential source) is removed from every command's environment unless
    that command sets ``keep_api_key_env = true``.  ``api_key`` (the
    resolved key value) is redacted from failure and timeout output before
    the tail is taken, so a command that echoes the key cannot leak it into
    the fixer prompt, the console, or the issue's saved error.
    ``api_key_env=None`` (no key configured) changes nothing.

    A timed-out command's whole process group is terminated and waited for
    before the timeout failure is returned, so no child process outlives the
    run (see :func:`_terminate_process_group`).  The same cleanup runs when
    the command is interrupted with Ctrl-C, before ``KeyboardInterrupt`` is
    re-raised.

    Output is decoded with replacement (``errors="replace"``): invalid bytes
    never raise, so a command with undecodable output still produces a normal
    failure or timeout result and follows the retry/rollback path.
    """
    for command in commands:
        env: dict[str, str] | None = None
        if api_key_env is not None and not command.keep_api_key_env:
            env = {key: value for key, value in os.environ.items() if key != api_key_env}
        try:
            process = subprocess.Popen(
                command.cmd,
                shell=True,
                cwd=project_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                # Invalid bytes become replacement characters instead of
                # raising ``UnicodeDecodeError``: a command whose output
                # cannot be decoded must still produce a normal failure (or
                # timeout) result, so its mutations follow the retry/rollback
                # path instead of escaping the runner.
                errors="replace",
                env=env,
                # Its own session and process group, so a timeout can kill
                # the command *and* everything it spawned (see below).
                start_new_session=True,
            )
        except OSError as exc:
            note = f"command could not be started: {exc}"
            return VerifyResult(
                passed=False,
                failures=(Failure(cmd=command.cmd, exit_code=None, output_tail=note),),
            )

        try:
            stdout, stderr = process.communicate(timeout=command.timeout)
        except subprocess.TimeoutExpired as exc:
            _terminate_process_group(process)
            partial = _redact_key(_combine(exc.stdout, exc.stderr), api_key)
            note = f"command timed out after {command.timeout:g}s"
            tail = output_tail(f"{partial}\n{note}" if partial else note)
            return VerifyResult(
                passed=False,
                failures=(
                    Failure(cmd=command.cmd, exit_code=None, output_tail=tail, timed_out=True),
                ),
            )
        except KeyboardInterrupt:
            _terminate_process_group(process)
            raise

        if process.returncode != 0:
            combined = _redact_key(_combine(stdout, stderr), api_key)
            tail = output_tail(combined)
            return VerifyResult(
                passed=False,
                failures=(
                    Failure(
                        cmd=command.cmd,
                        exit_code=process.returncode,
                        output_tail=tail,
                    ),
                ),
            )
    return VerifyResult(passed=True)


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    """Kill a timed-out command's whole process group and wait for it to finish.

    ``shell=True`` runs the command line through a shell, so the real work
    (the formatter, the test runner, ...) runs in child processes.  Killing
    only the shell — what ``subprocess.run`` does — leaves those running: a
    mutating fixup could then overwrite restored files after the run returned
    or race the next fixer round.  The command was started in its own process
    group (``start_new_session``), so the whole group is signalled at once;
    the pipes are then drained to EOF, which proves every writer has exited
    and reaps the child.  The drain is bounded: a writer that escaped the
    group or is stuck in uninterruptible I/O must not hang the run, and the
    caller already holds the partial output from the timeout exception.
    """
    # ``start_new_session`` makes the child the group leader, so its pid is
    # the group id.  Do not look the group up with ``os.getpgid``: the shell
    # may already have exited while its children still hold the pipes open,
    # and the dead (zombie) leader makes ``getpgid`` fail on some platforms
    # (e.g. macOS) even though the group is still alive.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        # The group is already gone: fall back to the direct child.
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.communicate(timeout=_TERMINATE_WAIT_SECONDS)
    # The drain decodes with replacement (the Popen was created with
    # ``errors="replace"``), so invalid bytes cannot raise here; the cleanup
    # output is discarded anyway.
    except (subprocess.TimeoutExpired, OSError):
        pass


def _redact_key(text: str, api_key: str | None) -> str:
    """Remove the resolved API key from command output before it is tailed.

    Output may be a JSON error log where escaping changes the key's
    representation, so the redaction decodes JSON string values too.
    """
    return redact_json_text(text, api_key)


def _combine(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    parts: list[str] = []
    for stream in (stdout, stderr):
        if stream is None:
            continue
        if isinstance(stream, bytes):
            parts.append(stream.decode("utf-8", errors="replace"))
        else:
            parts.append(stream)
    return "".join(parts)


__all__ = [
    "FAILURE_OUTPUT_TAIL_CHARS",
    "Failure",
    "VerifyResult",
    "output_tail",
    "run_commands",
]
