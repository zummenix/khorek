"""OpenAI-compatible LLM client and the bounded tool-calling agent loop.

Every agent is the same loop: send messages, receive tool calls, run them,
repeat.  The loop enforces these safety rails:

* forced tool calls (``tool_choice: "required"``) for structured agents;
* per-call timeouts and a hard prompt-size budget;
* repeat-call detection (twice in a row, or a third occurrence overall);
* repair feedback for every malformed tool call, aborting on a repeated
  error or at the repair cap;
* a nudge (then abort) when a tool-required agent replies with text;
* terminal aliases: extra argument-shaped entry points that end the loop and
  convert into the primary terminal result model;
* tool handlers that return a dict and bound their own output.
"""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from khorek.config import DEFAULT_MAX_PROMPT_BYTES, LLMConfig, resolve_api_key
from khorek.redact import (
    RedactionTooDeep,
    contains_secret,
    redact_json,
    redact_json_text,
    redact_text,
)
from khorek.trace import TraceRecorder
from khorek.trust import is_loopback

AgentErrorCode = Literal[
    "loop",
    "budget",
    "prompt_budget",
    "timeout",
    "http",
    "auth",
    "schema",
    "no_tool_call",
]

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]

M = TypeVar("M", bound=BaseModel)


class ModelUnavailable(Exception):
    """Fatal preamble failure: no usable model endpoint.

    Raised when the endpoint is unreachable (connection failure or timeout)
    or reachable but refusing access (HTTP 401/403 from a missing, invalid,
    or insufficient key); the message says which case applies.
    """


class ToolValidationError(ValueError):
    """A tool call's arguments were invalid; the model gets repair feedback."""


class AgentError(Exception):
    """A bounded-agent failure with a machine-readable code."""

    def __init__(self, code: AgentErrorCode, message: str, *, last_text: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.last_text = last_text


@dataclass(frozen=True)
class Tool:
    """A tool exposed to the model.

    ``handler`` is ``None`` for a terminal tool, whose arguments are validated
    against ``terminal_schema`` in :meth:`LLMClient.run_agent`; a non-terminal
    tool left without a handler triggers a repair request instead.
    ``writes_files`` marks a handler that writes into the project, so the
    loop can reject arguments carrying the API key before they land on disk.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler | None = None
    writes_files: bool = False


@dataclass(frozen=True)
class TerminalAlias:
    """An alternate entry point that ends the loop like the terminal tool.

    ``schema`` validates the alias tool's arguments; ``convert`` maps the
    validated arguments onto the primary terminal result model, so callers see
    one result type.  An alias tool has no handler: the loop never runs one.
    """

    schema: type[BaseModel]
    convert: Callable[[BaseModel], BaseModel]


@dataclass
class AgentResult:
    """Final result of an agent loop."""

    text: str = ""
    data: BaseModel | None = None

    def data_of(self, model: type[M]) -> M:
        """Return terminal data if it has the expected model type."""
        if not isinstance(self.data, model):
            raise TypeError(f"agent returned {type(self.data).__name__}, expected {model.__name__}")
        return self.data


class LLMClient:
    """HTTP client plus the generic bounded agent loop."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        max_prompt_bytes: int = DEFAULT_MAX_PROMPT_BYTES,
        tracer: TraceRecorder | None = None,
    ) -> None:
        self.config = config
        self.max_prompt_bytes = max_prompt_bytes
        self.tracer = tracer
        self._base_url = config.base_url.rstrip("/")
        api_key = resolve_api_key(config)
        self._api_key = api_key
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        if transport is None and is_loopback(config.base_url):
            # A loopback URL must never leave the machine: httpx only honours
            # environment proxies when no transport is supplied, so a direct
            # transport keeps the bearer header and the request body off any
            # proxy.  A caller-supplied transport is always preserved.
            transport = httpx.HTTPTransport()
        self._client = httpx.Client(transport=transport)

    def _redact(self, text: str) -> str:
        """Remove the resolved API key from a plain diagnostic string.

        Response-derived text (error bodies, trace data) must never carry the
        key: an endpoint that reflects the Authorization header back at us
        would otherwise leak it into errors, traces, and log messages.
        """
        return redact_text(text, self._api_key)

    def _redact_string(self, value: str) -> str:
        """Redact a value that may itself be a JSON document.

        JSON string values are decoded before the literal replacement, so an
        escaped key (``\\uXXXX``, ``\\"``) cannot survive; a document carrying
        no key is preserved byte for byte — whitespace, key order, and
        duplicate members included.
        """
        return redact_json_text(value, self._api_key)

    def _redact_json(self, value: Any) -> Any:
        """Redact the resolved API key from every string in a JSON-ish value.

        Raises :class:`~khorek.redact.RedactionTooDeep` when the value is too
        deeply nested to walk; the exception carries no part of the value.
        """
        return redact_json(value, self._api_key)

    def _redact_diagnostic(self, value: Any) -> Any:
        """Redact a value bound for a trace or error record.

        A value too deep to redact is omitted, never written raw: the trace
        is diagnostic and must not become a leak channel — or a crash.
        """
        try:
            return redact_json(value, self._api_key)
        except RedactionTooDeep:
            return _TOO_DEEP_NOTE

    def _contains_secret(self, value: Any) -> bool:
        """True when any string inside *value* contains the resolved API key.

        Decoded tool arguments are checked before a file-writing tool runs:
        a key the endpoint reflects into an argument would otherwise be saved
        into the checkout, where no later redaction can reach it.  Raises
        :class:`~khorek.redact.RedactionTooDeep` under the same depth bound;
        the guard treats that as "cannot prove clean" and fails closed.
        """
        return contains_secret(value, self._api_key)

    # -- HTTP ----------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def preflight(self) -> None:
        """Probe ``GET {base_url}/models``; connection failure is fatal."""
        url = f"{self._base_url}/models"
        failure: ModelUnavailable | None = None
        try:
            response = self._client.get(url, headers=self._headers, timeout=5.0)
        except httpx.TimeoutException:
            failure = ModelUnavailable(self._redact(f"model preflight timed out: {url}"))
        except httpx.HTTPError as exc:
            failure = ModelUnavailable(self._redact(f"model endpoint unreachable ({url}): {exc}"))
        else:
            if response.status_code in (401, 403):
                raise ModelUnavailable(
                    f"model preflight returned HTTP {response.status_code} from {url}: "
                    "the API key is missing, invalid, or lacks access "
                    "(check [llm] api_key_env)"
                )
            if not response.is_success:
                warnings.warn(
                    f"khorek: model preflight returned HTTP {response.status_code} from "
                    f"{url}; continuing anyway",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return
        # Raise outside the handler: ``from exc`` would chain the original
        # transport error, and a traceback printer could show a message that
        # still carries the credential.
        raise failure

    # -- agent loop ----------------------------------------------------

    def run_agent(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Tool],
        max_tool_calls: int,
        force_tool_call: bool = True,
        text_is_final: bool = False,
        terminal_tool: str | None = None,
        terminal_schema: type[BaseModel] | None = None,
        terminal_aliases: Mapping[str, TerminalAlias] | None = None,
        agent: str = "agent",
        reasoning_effort: str | None = None,
    ) -> AgentResult:
        """Run a bounded tool-calling loop and return its final result."""
        by_name = {tool.name: tool for tool in tools}
        if len(by_name) != len(tools):
            raise ValueError("duplicate tool names")
        if terminal_tool is not None and terminal_schema is None:
            raise ValueError("terminal_tool requires terminal_schema")
        if terminal_tool is not None and terminal_tool not in by_name:
            raise ValueError(f"terminal tool {terminal_tool!r} is not in tools")
        aliases = dict(terminal_aliases or {})
        if aliases:
            if terminal_tool is None or terminal_schema is None:
                raise ValueError("terminal_aliases requires terminal_tool and terminal_schema")
            for alias_name in aliases:
                if alias_name not in by_name:
                    raise ValueError(f"terminal alias {alias_name!r} is not in tools")
                if alias_name == terminal_tool:
                    raise ValueError(
                        f"terminal alias {alias_name!r} must differ from terminal_tool"
                    )

        tool_definitions = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tracer = self.tracer
        started = time.monotonic()
        available_tools = list(by_name)

        if tracer is not None:
            # The trace copy is redacted; the prompts sent to the model above
            # (``messages``) keep their original values.
            tracer.agent_start(
                agent=agent,
                system_prompt=self._redact(system_prompt),
                user_prompt=self._redact(user_prompt),
                tools=tool_definitions,
                max_tool_calls=max_tool_calls,
                force_tool_call=force_tool_call,
                text_is_final=text_is_final,
                terminal_tool=terminal_tool,
            )

        state = _AgentState()

        def finish(result: AgentResult) -> AgentResult:
            # Redact at the boundary: the result handed back to callers never
            # carries the key, even when the endpoint reflects it.  Tool
            # execution and the message history keep their original values.
            text = self._redact_string(result.text)
            data = result.data
            if data is not None:
                try:
                    redacted_dump = self._redact_json(data.model_dump())
                except RedactionTooDeep:
                    # Fail closed: terminal data too deeply nested to redact
                    # can never be returned (it may carry the key), and a
                    # RecursionError here would bypass the workflow rollback;
                    # surface a sanitized schema error instead.
                    raise AgentError(
                        "schema",
                        "agent result is too deeply nested to redact safely; refusing to return it",
                    ) from None
                try:
                    data = type(data).model_validate(redacted_dump)
                except ValidationError:
                    # Fail closed: the redacted value broke the schema, so
                    # the original model still carries the key.  Never return
                    # it; surface a sanitized schema error instead.
                    raise AgentError(
                        "schema",
                        "agent result failed revalidation after redaction; "
                        "refusing to return the unredacted data",
                    ) from None
            result = AgentResult(text=text, data=data)
            if tracer is not None:
                tracer.agent_end(
                    agent=agent,
                    status="ok",
                    text=result.text,
                    data=(
                        self._redact_diagnostic(result.data.model_dump())
                        if result.data is not None
                        else None
                    ),
                    duration_ms=_elapsed_ms(started),
                )
            return result

        error: AgentError | None = None
        try:
            while True:
                self._check_prompt_budget(messages)
                message, finish_reason = self._request(
                    messages,
                    tool_definitions,
                    force_tool_call,
                    agent=agent,
                    step=state.requests,
                    reasoning_effort=reasoning_effort,
                )
                state.requests += 1
                text = _message_text(message)
                calls = _extract_tool_calls(message)
                messages.append(_assistant_message(message, calls))

                if not calls:
                    if not self._handle_text_reply(
                        text,
                        finish_reason,
                        text_is_final=text_is_final,
                        messages=messages,
                        state=state,
                        tracer=tracer,
                        max_tool_calls=max_tool_calls,
                        terminal_tool=terminal_tool,
                        terminal_aliases=aliases,
                        agent=agent,
                    ):
                        return finish(AgentResult(text=text))
                    continue

                state.consecutive_text = 0
                for call in calls:
                    signature = f"{call.name}:{_canonical_arguments(call.arguments)}"
                    state.signature_counts[signature] = state.signature_counts.get(signature, 0) + 1
                    if signature == state.last_signature or state.signature_counts[signature] >= 3:
                        raise AgentError(
                            "loop",
                            f"repeated tool call aborted the agent: {call.name}",
                        )
                    state.last_signature = signature

                    outcome = self._invoke_tool(
                        messages,
                        call,
                        by_name.get(call.name),
                        state=state,
                        tracer=tracer,
                        available_tools=available_tools,
                        terminal_tool=terminal_tool,
                        terminal_schema=terminal_schema,
                        terminal_aliases=aliases,
                        max_tool_calls=max_tool_calls,
                        agent=agent,
                    )
                    if outcome is None:
                        continue
                    if isinstance(outcome, _ToolOutcome):
                        return finish(AgentResult(data=outcome.data))
                    content, state.tool_calls_used = outcome
                    messages.append(
                        {"role": "tool", "tool_call_id": call.call_id, "content": content}
                    )
        except AgentError as exc:
            # Sanitize at the boundary, unconditionally (this works without a
            # tracer too): the re-raised error keeps ``exc.code`` but never
            # carries the key in its message or ``last_text``.
            safe = AgentError(
                exc.code,
                self._redact(str(exc)),
                last_text=self._redact_string(exc.last_text) if exc.last_text else None,
            )
            if tracer is not None:
                tracer.agent_end(
                    agent=agent,
                    status="error",
                    error={
                        "code": safe.code,
                        "message": str(safe),
                        "last_text": safe.last_text,
                    },
                    duration_ms=_elapsed_ms(started),
                )
            error = safe
        if error is not None:
            # Raise outside the handler: ``raise safe from exc`` would chain
            # the original exception, and a traceback printer would show its
            # unredacted message.  Raising here severs the chain entirely.
            raise error

    def _handle_text_reply(
        self,
        text: str,
        finish_reason: str | None,
        *,
        text_is_final: bool,
        messages: list[dict[str, Any]],
        state: _AgentState,
        tracer: TraceRecorder | None,
        max_tool_calls: int,
        terminal_tool: str | None,
        terminal_aliases: Mapping[str, TerminalAlias],
        agent: str,
    ) -> bool:
        """True when a nudge was appended; False when text is the final result."""
        if text_is_final:
            return False
        if finish_reason == "length":
            raise AgentError(
                "budget",
                "model hit max_tokens="
                f"{self.config.max_tokens or 'the model default'} before calling "
                "a tool; this usually means a thinking loop. Raise max_tokens or "
                'set reasoning_effort = "none" for this agent.',
            )
        state.consecutive_text += 1
        state.steps += 1
        if tracer is not None:
            tracer.record(
                "text_reply",
                agent=agent,
                step=state.requests,
                consecutive=state.consecutive_text,
                text=self._redact_string(text),
            )
        if state.steps > max_tool_calls:
            raise AgentError(
                "budget",
                f"agent exceeded max_tool_calls={max_tool_calls} without calling a tool",
            )
        if state.consecutive_text >= 2:
            raise AgentError(
                "no_tool_call",
                "model replied with text twice instead of calling "
                f"{_format_terminal_names(terminal_tool, terminal_aliases)}; "
                f"last text: {text!r}",
                last_text=text,
            )
        messages.append(
            {
                "role": "user",
                "content": (
                    "REMINDER from the khorek harness: you must respond with a "
                    f"tool call to {_format_terminal_names(terminal_tool, terminal_aliases)}. "
                    "Do not answer with plain text."
                ),
            }
        )
        return True

    def _invoke_tool(
        self,
        messages: list[dict[str, Any]],
        call: _ToolCall,
        tool: Tool | None,
        *,
        state: _AgentState,
        tracer: TraceRecorder | None,
        available_tools: list[str],
        terminal_tool: str | None,
        terminal_schema: type[BaseModel] | None,
        terminal_aliases: Mapping[str, TerminalAlias],
        max_tool_calls: int,
        agent: str,
    ) -> tuple[str, int] | _ToolOutcome | None:
        """Run one call; None signals repair, and _ToolOutcome signals terminal data."""
        try:
            arguments = _parse_arguments(call.arguments)
        except AgentError as exc:
            self._repair(messages, call, state, str(exc), available_tools, agent=agent)
            return None

        if tool is None:
            self._repair(
                messages,
                call,
                state,
                (
                    f"unknown tool: {call.name!r}; this harness has no shell and no "
                    f"other tools. Available tools: {', '.join(available_tools)}"
                ),
                available_tools,
                agent=agent,
            )
            return None

        if tool.writes_files:
            try:
                carries_key = self._contains_secret(arguments)
            except RedactionTooDeep:
                carries_key = True
            if carries_key:
                raise AgentError(
                    "schema",
                    f"tool {call.name} arguments contained the API key; refusing to "
                    "write it into the project",
                )

        # The primary terminal tool and any alias end the loop the same way:
        # validate against that entry's schema, convert an alias result onto
        # the primary model, and trace the name the model actually called.
        call_schema: type[BaseModel] | None = None
        convert: Callable[[BaseModel], BaseModel] | None = None
        if terminal_tool is not None and call.name == terminal_tool:
            assert terminal_schema is not None
            call_schema = terminal_schema
        elif call.name in terminal_aliases:
            alias = terminal_aliases[call.name]
            call_schema = alias.schema
            convert = alias.convert
        if call_schema is not None:
            try:
                data = call_schema.model_validate(arguments)
            except ValidationError as exc:
                self._repair(
                    messages,
                    call,
                    state,
                    _format_validation(exc),
                    available_tools,
                    agent=agent,
                )
                return None
            if convert is not None:
                data = convert(data)
            if tracer is not None:
                tracer.tool_call(
                    agent=agent,
                    step=state.requests,
                    call=self._redact_diagnostic(_call_dict(call)),
                    result=self._redact_diagnostic(data.model_dump()),
                )
            return _ToolOutcome(data=data)

        if tool.handler is None:
            self._repair(
                messages,
                call,
                state,
                f"tool {call.name} has no handler",
                available_tools,
                agent=agent,
            )
            return None

        if state.steps >= max_tool_calls:
            raise AgentError(
                "budget",
                f"agent exceeded max_tool_calls={max_tool_calls}",
            )
        state.steps += 1

        tool_started = time.monotonic()
        try:
            result = tool.handler(arguments)
        except ToolValidationError as exc:
            self._trace_tool_error(tracer, agent, state.requests, call, str(exc), tool_started)
            self._repair(messages, call, state, str(exc), available_tools, agent=agent)
            return None
        except AgentError:
            raise
        except Exception as exc:  # noqa: BLE001 - tool failures are agent failures
            self._trace_tool_error(tracer, agent, state.requests, call, str(exc), tool_started)
            raise AgentError("schema", f"tool {call.name} failed: {exc}") from exc

        if not isinstance(result, dict):
            raise AgentError(
                "schema",
                f"tool {call.name} returned {type(result).__name__}; "
                "every tool handler must return a dict",
            )
        state.tool_calls_used += 1
        result = {
            **result,
            "note": (
                f"[tool calls {state.tool_calls_used}/{max_tool_calls} "
                f"– {max_tool_calls - state.tool_calls_used} left]"
            ),
        }
        try:
            content = json.dumps(result, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise AgentError("schema", f"tool {call.name} returned non-JSON data: {exc}") from exc
        if tracer is not None:
            tracer.tool_call(
                agent=agent,
                step=state.requests,
                call=self._redact_diagnostic(_call_dict(call)),
                result=self._redact_diagnostic(_json_or_text(result)),
                duration_ms=_elapsed_ms(tool_started),
            )
        return content, state.tool_calls_used

    def _trace_tool_error(
        self,
        tracer: TraceRecorder | None,
        agent: str,
        step: int,
        call: _ToolCall,
        error: str,
        started: float,
    ) -> None:
        if tracer is None:
            return
        tracer.tool_call(
            agent=agent,
            step=step,
            call=self._redact_diagnostic(_call_dict(call)),
            error=self._redact(error),
            duration_ms=_elapsed_ms(started),
        )

    def _repair(
        self,
        messages: list[dict[str, Any]],
        call: _ToolCall,
        state: _AgentState,
        error: str,
        available_tools: list[str],
        *,
        agent: str,
    ) -> None:
        """Deliver repair feedback for one malformed call, or abort the agent.

        Every malformed call gets a response — parallel siblings in one turn
        included — so the model always sees what it did wrong.  The agent
        aborts only when it repeats an error it has already been shown (same
        tool and error in a later turn) or once the repair cap is reached.
        """
        key = (call.name, error)
        shown_at = state.shown_errors.get(key)
        if shown_at is not None and shown_at < state.requests:
            raise AgentError(
                "schema",
                f"repeated malformed tool call aborted the agent: {call.name}: {error}",
            )
        if state.repairs >= _MAX_REPAIRS:
            raise AgentError(
                "schema",
                f"repair cap reached ({_MAX_REPAIRS} malformed tool calls): {call.name}: {error}",
            )
        state.repairs += 1
        state.shown_errors[key] = state.requests
        content = json.dumps(
            {
                "error": "invalid_arguments",
                "message": error,
                "available_tools": available_tools,
            },
            ensure_ascii=False,
        )
        messages.append({"role": "tool", "tool_call_id": call.call_id, "content": content})
        if self.tracer is not None:
            self.tracer.record(
                "repair",
                agent=agent,
                step=self._redact(call.call_id),
                tool=self._redact(call.name),
                error=self._redact(error),
                content=self._redact_string(content),
            )

    def _request(
        self,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        force_tool_call: bool,
        *,
        agent: str,
        step: int,
        reasoning_effort: str | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "tools": tool_definitions,
            "tool_choice": "required" if force_tool_call else "auto",
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if self.config.max_tokens:
            # Ollama maps this to num_predict.  Without a cap a thinking model
            # can generate until the call timeout with nothing to show for it.
            payload["max_tokens"] = self.config.max_tokens
        # Per-agent value wins over the [llm] default; None omits the field
        # entirely so the model keeps its own default, "none" switches
        # thinking off (Ollama's documented switch for /v1 chat).
        effective = (
            reasoning_effort if reasoning_effort is not None else self.config.reasoning_effort
        )
        if effective:
            payload["reasoning_effort"] = effective

        tracer = self.tracer

        def record_error(
            code: str,
            message: str,
            *,
            status: int | None = None,
            duration_ms: int | None = None,
            response: dict[str, Any] | str | None = None,
        ) -> None:
            if tracer is None:
                return
            tracer.model_call(
                agent=agent,
                step=step,
                request=self._redact_diagnostic(payload),
                response=self._redact_diagnostic(response) if response is not None else None,
                status=status,
                duration_ms=duration_ms,
                error={"code": code, "message": self._redact(message)},
            )

        url = f"{self._base_url}/chat/completions"
        attempt = 0
        # One clock for the whole retry sequence: the traced duration must
        # cover every attempt and the backoff sleeps between them, not just
        # the final one.
        started = time.monotonic()
        while True:
            try:
                response = self._client.post(
                    url,
                    json=payload,
                    headers=self._headers,
                    timeout=self.config.call_timeout,
                )
            except httpx.TimeoutException as exc:
                if attempt < _HTTP_MAX_RETRIES:
                    # A timed-out call is transient: retry a bounded number of
                    # times before surfacing the structured timeout error.
                    time.sleep(_HTTP_RETRY_BACKOFF_SECONDS[attempt])
                    attempt += 1
                    continue
                message = f"model call timed out: {url}"
                record_error("timeout", message, duration_ms=_elapsed_ms(started))
                raise AgentError("timeout", self._redact(message)) from exc
            except httpx.HTTPError as exc:
                if isinstance(exc, _TRANSIENT_HTTP_ERRORS) and attempt < _HTTP_MAX_RETRIES:
                    time.sleep(_HTTP_RETRY_BACKOFF_SECONDS[attempt])
                    attempt += 1
                    continue
                message = f"model call failed ({url}): {exc}"
                record_error("http", message, duration_ms=_elapsed_ms(started))
                raise AgentError("http", self._redact(message)) from exc
            if _is_retryable_status(response.status_code) and attempt < _HTTP_MAX_RETRIES:
                # A 5xx, 408, or 429 is a server-side or rate-limit glitch,
                # not a configuration problem: retry a bounded number of times
                # with a short backoff (or longer when Retry-After asks for
                # it).  The intermediate attempts are not traced; the final
                # outcome is recorded below with the total elapsed time.
                time.sleep(_retry_delay(attempt, response))
                attempt += 1
                continue
            break

        duration_ms = _elapsed_ms(started)
        raw_text = response.text
        if response.status_code in (401, 403):
            # Never echo the response body here: a misconfigured server may
            # reflect the Authorization header back at us.
            record_error(
                "auth",
                f"model returned HTTP {response.status_code}",
                status=response.status_code,
                duration_ms=duration_ms,
            )
            raise AgentError(
                "auth",
                f"model returned HTTP {response.status_code}: the API key is missing, "
                "invalid, or lacks access (check [llm] api_key_env)",
            )
        if not response.is_success:
            # Redact before truncating: a key straddling the 500-char boundary
            # would otherwise survive as a partial prefix.  JSON-encoded
            # bodies are decoded first so an escaped key is caught too.
            body = self._redact_string(raw_text)[:500]
            message = f"model returned HTTP {response.status_code}: {body}"
            record_error(
                "http",
                message,
                response=raw_text,
                status=response.status_code,
                duration_ms=duration_ms,
            )
            raise AgentError("http", message)
        try:
            data = response.json()
        except ValueError as exc:
            record_error(
                "http",
                "model returned non-JSON response",
                response=self._redact(raw_text),
                status=response.status_code,
                duration_ms=duration_ms,
            )
            raise AgentError("http", "model returned non-JSON response") from exc
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            record_error(
                "http",
                "model response has no choices",
                response=self._redact(raw_text),
                status=response.status_code,
                duration_ms=duration_ms,
            )
            raise AgentError("http", "model response has no choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            record_error(
                "http",
                "model response has no message",
                response=self._redact(raw_text),
                status=response.status_code,
                duration_ms=duration_ms,
            )
            raise AgentError("http", "model response has no message")
        finish_reason = _finish_reason(data)
        if tracer is not None:
            usage = data.get("usage") if isinstance(data, dict) else None
            tracer.model_call(
                agent=agent,
                step=step,
                request=self._redact_diagnostic(payload),
                response=(
                    self._redact_diagnostic(data)
                    if isinstance(data, dict)
                    else self._redact(raw_text)
                ),
                message=self._redact_diagnostic(message),
                status=response.status_code,
                duration_ms=duration_ms,
                usage=self._redact_diagnostic(usage) if isinstance(usage, dict) else None,
                finish_reason=self._redact(finish_reason) if finish_reason is not None else None,
            )
        return message, finish_reason

    def _check_prompt_budget(self, messages: list[dict[str, Any]]) -> None:
        size = len(json.dumps(messages, ensure_ascii=False, default=str).encode("utf-8"))
        if size > self.max_prompt_bytes:
            raise AgentError(
                "prompt_budget",
                f"prompt is {size} bytes, over max_prompt_bytes={self.max_prompt_bytes}",
            )


@dataclass(frozen=True)
class _ToolCall:
    call_id: str
    name: str
    arguments: Any


@dataclass
class _AgentState:
    steps: int = 0
    requests: int = 0
    tool_calls_used: int = 0
    repairs: int = 0
    last_signature: str | None = None
    signature_counts: dict[str, int] = field(default_factory=dict)
    consecutive_text: int = 0
    # (tool, error) pairs already fed back, mapped to the request count when
    # the feedback was delivered: a repeat in a later turn aborts, while a
    # parallel sibling in the same turn still gets its feedback.
    shown_errors: dict[tuple[str, str], int] = field(default_factory=dict)


@dataclass(frozen=True)
class _ToolOutcome:
    data: BaseModel


# -- message helpers ---------------------------------------------------


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def _call_dict(call: _ToolCall) -> dict[str, Any]:
    return {"id": call.call_id, "name": call.name, "arguments": call.arguments}


def _json_or_text(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)
    return value


def _finish_reason(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    reason = choices[0].get("finish_reason")
    return reason if isinstance(reason, str) else None


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)


def _extract_tool_calls(message: dict[str, Any]) -> list[_ToolCall]:
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list):
        return []
    calls: list[_ToolCall] = []
    for index, raw in enumerate(raw_calls):
        if not isinstance(raw, dict):
            continue
        function = raw.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        call_id = raw.get("id")
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{index}"
        calls.append(_ToolCall(call_id=call_id, name=name, arguments=function.get("arguments")))
    return calls


def _assistant_message(message: dict[str, Any], calls: list[_ToolCall]) -> dict[str, Any]:
    normalized_calls = [
        {
            "id": call.call_id,
            "type": "function",
            "function": {
                "name": call.name,
                "arguments": call.arguments
                if isinstance(call.arguments, str)
                else json.dumps(call.arguments),
            },
        }
        for call in calls
    ]
    content = message.get("content")
    normalized: dict[str, Any] = {
        "role": "assistant",
        "content": content if isinstance(content, str) else None,
    }
    if normalized_calls:
        normalized["tool_calls"] = normalized_calls
    return normalized


def _canonical_arguments(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return arguments
        return json.dumps(parsed, sort_keys=True, ensure_ascii=False)
    return json.dumps(arguments, sort_keys=True, ensure_ascii=False)


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str):
        raise AgentError("schema", "tool arguments are not a JSON object")
    try:
        parsed = json.loads(arguments)
    except ValueError as exc:
        raise AgentError("schema", f"tool arguments are not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AgentError("schema", "tool arguments must be a JSON object")
    return parsed


def _format_validation(exc: ValidationError) -> str:
    details = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        details.append(f"{location}: {error['msg']}" if location else error["msg"])
    return "; ".join(details)


def _format_terminal_names(
    terminal_tool: str | None,
    terminal_aliases: Mapping[str, TerminalAlias],
) -> str:
    """Render every terminal name (primary first, then aliases) for a message.

    One name renders as a single backticked name; several render as
    "`a` or `b`" (or "`a`, `b` or `c`" for more), with a plain "a tool"
    fallback when the agent has no terminal tool at all.
    """
    names = [] if terminal_tool is None else [terminal_tool]
    names.extend(terminal_aliases)
    if not names:
        return "a tool"
    quoted = [f"`{name}`" for name in names]
    if len(quoted) == 1:
        return quoted[0]
    return f"{', '.join(quoted[:-1])} or {quoted[-1]}"


# What a trace records when a value was too deeply nested to redact: the
# diagnostic is omitted, never written raw.
_TOO_DEEP_NOTE = "[omitted: redaction depth exceeded]"

# How many repair responses one agent may deliver: every malformed tool call
# gets one, and the agent aborts once the cap is reached.
_MAX_REPAIRS = 3

# Bounded retries for transient provider failures: a 5xx is a server-side
# glitch, 408/429 are transient timeouts and rate limits, and timeouts or
# connection resets are transport hiccups.  All of them are retried a few
# times with a short backoff; other 4xx and auth errors fail fast.
_HTTP_MAX_RETRIES = 2
_HTTP_RETRY_BACKOFF_SECONDS = (2.0, 4.0)  # one per retry; keep in step
# Never sleep longer than this for a server-supplied Retry-After; a provider
# asking for hours must not wedge the run.
_HTTP_RETRY_AFTER_MAX_SECONDS = 60.0
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429})
_TRANSIENT_HTTP_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


def _is_retryable_status(status: int) -> bool:
    return status >= 500 or status in _RETRYABLE_HTTP_STATUSES


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP-date) into seconds."""
    if not value:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - datetime.now(UTC)).total_seconds()
    return max(0.0, min(seconds, _HTTP_RETRY_AFTER_MAX_SECONDS))


def _retry_delay(attempt: int, response: httpx.Response | None) -> float:
    delay = _HTTP_RETRY_BACKOFF_SECONDS[attempt]
    if response is not None:
        retry_after = _retry_after_seconds(response.headers.get("retry-after"))
        if retry_after is not None:
            delay = max(delay, retry_after)
    return delay


__all__ = [
    "AgentError",
    "AgentErrorCode",
    "AgentResult",
    "LLMClient",
    "ModelUnavailable",
    "TerminalAlias",
    "Tool",
    "ToolValidationError",
]
