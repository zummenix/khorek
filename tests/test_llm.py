"""LLM client: preflight, tool loop, budgets, repair, nudge, auth, redaction."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from khorek.agents.aspect import IssueReport
from khorek.agents.fixer import FixReport
from khorek.agents.tools import read_only_tools
from khorek.config import ConfigError, LLMConfig
from khorek.llm import (
    AgentError,
    AgentResult,
    LLMClient,
    ModelUnavailable,
    TerminalAlias,
    Tool,
    ToolValidationError,
)
from khorek.trace import TraceRecorder, TraceStore
from tests.conftest import FakeModel, text_message, tool_message


class Report(BaseModel):
    value: str


class StrictReport(BaseModel):
    """A terminal model whose validation fails on redacted values."""

    value: str = Field(pattern=r"^[a-z]+$")


class DeepReport(BaseModel):
    """A terminal model whose payload can be nested arbitrarily deep."""

    payload: dict[str, Any]


class EmptyArgs(BaseModel):
    """An alias argument model: no fields, no extras."""

    model_config = ConfigDict(extra="forbid")


def _config() -> LLMConfig:
    return LLMConfig(
        base_url="http://model.test/v1",
        model="fake-model",
        reasoning_effort="none",
        temperature=0.0,
        call_timeout=5.0,
    )


def _client(
    fake: FakeModel,
    *,
    max_prompt_bytes: int = 400_000,
) -> LLMClient:
    return LLMClient(
        _config(),
        transport=fake.transport,
        max_prompt_bytes=max_prompt_bytes,
    )


def _echo(arguments: dict[str, Any]) -> dict[str, Any]:
    text = arguments.get("text")
    if not isinstance(text, str):
        raise ToolValidationError("text must be a string")
    return {"echo": text}


def _echo_tool() -> Tool:
    return Tool(
        name="echo",
        description="Echo text.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        handler=_echo,
    )


def _report_tool() -> Tool:
    return Tool(
        name="report",
        description="Finish.",
        parameters=Report.model_json_schema(),
        handler=None,
    )


def _report_empty_tool() -> Tool:
    return Tool(
        name="report_empty",
        description="Finish with nothing to report.",
        parameters=EmptyArgs.model_json_schema(),
        handler=None,
    )


def _to_report(_arguments: BaseModel) -> Report:
    return Report(value="clean")


def _clean_alias() -> TerminalAlias:
    return TerminalAlias(schema=EmptyArgs, convert=_to_report)


def test_agent_result_data_of_checks_type_and_returns_same_object() -> None:
    fix_report = FixReport(fixed=True, summary="done")
    with pytest.raises(TypeError, match="agent returned FixReport, expected IssueReport"):
        AgentResult(data=fix_report).data_of(IssueReport)

    issue_report = IssueReport(issues=[])
    assert AgentResult(data=issue_report).data_of(IssueReport) is issue_report


def _run(
    client: LLMClient,
    *,
    force: bool = True,
    text_final: bool = False,
    max_calls: int = 10,
    tools: list[Tool] | None = None,
    terminal: str | None = "report",
) -> Any:
    tool_list = tools if tools is not None else [_echo_tool(), _report_tool()]
    return client.run_agent(
        system_prompt="system",
        user_prompt="user",
        tools=tool_list,
        max_tool_calls=max_calls,
        force_tool_call=force,
        text_is_final=text_final,
        terminal_tool=terminal,
        terminal_schema=Report if terminal else None,
    )


def _deep_structure(depth: int) -> dict[str, Any]:
    """A dict nested *depth* levels deep — pathological for recursive walks."""
    node: dict[str, Any] = {"leaf": "x"}
    for _ in range(depth):
        node = {"child": node}
    return node


def test_preflight_connection_error_is_fatal() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(ModelUnavailable, match="unreachable"):
        client.preflight()


def test_preflight_traceback_never_shows_the_original_key(monkeypatch) -> None:
    """The preflight failure must not chain the key-carrying transport error.

    A traceback printer walks ``__cause__``/``__context__``; the original
    httpx error can mention the credential, so the chain must be severed.
    """
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused for sk-test-secret")

    client = LLMClient(_auth_config(monkeypatch), transport=httpx.MockTransport(handler))
    with pytest.raises(ModelUnavailable) as exc_info:
        client.preflight()
    assert "sk-test-secret" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "sk-test-secret" not in rendered
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


def test_preflight_timeout_is_fatal() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(ModelUnavailable, match="timed out"):
        client.preflight()


def test_preflight_non_2xx_only_warns() -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(404))
    client = LLMClient(_config(), transport=transport)
    with pytest.warns(RuntimeWarning, match="preflight"):
        client.preflight()


def test_loop_executes_tools_then_returns_terminal_result() -> None:
    fake = FakeModel(
        [
            tool_message("echo", {"text": "hi"}),
            tool_message("report", {"value": "done"}),
        ]
    )
    result = _run(_client(fake))
    assert isinstance(result.data, Report)
    assert result.data.value == "done"
    assert fake.chat_calls == 2
    assert "hi" in fake.tool_results()[0]
    assert fake.chat_requests[0]["tool_choice"] == "required"


def test_repeat_call_twice_in_a_row_aborts_loop() -> None:
    fake = FakeModel(
        [
            tool_message("echo", {"text": "same"}),
            tool_message("echo", {"text": "same"}),
        ]
    )
    with pytest.raises(AgentError) as exc_info:
        _run(_client(fake))
    assert exc_info.value.code == "loop"
    assert fake.chat_calls == 2


def test_repeat_call_three_times_overall_aborts_loop() -> None:
    fake = FakeModel(
        [
            tool_message("echo", {"text": "a"}),
            tool_message("echo", {"text": "b"}),
            tool_message("echo", {"text": "a"}),
            tool_message("echo", {"text": "a"}),
        ]
    )
    with pytest.raises(AgentError) as exc_info:
        _run(_client(fake))
    assert exc_info.value.code == "loop"
    assert fake.chat_calls == 4


def test_tool_call_budget_aborts() -> None:
    fake = FakeModel(
        [
            tool_message("echo", {"text": "one"}),
            tool_message("echo", {"text": "two"}),
        ]
    )
    with pytest.raises(AgentError) as exc_info:
        _run(_client(fake), max_calls=1)
    assert exc_info.value.code == "budget"
    assert fake.chat_calls == 2


def test_text_reply_gets_nudge_then_aborts_and_keeps_text() -> None:
    fake = FakeModel([text_message("first text"), text_message("second text")])
    with pytest.raises(AgentError) as exc_info:
        _run(_client(fake))
    error = exc_info.value
    assert error.code == "no_tool_call"
    assert error.last_text == "second text"
    assert "second text" in str(error)
    assert fake.chat_calls == 2
    reminder = fake.chat_requests[1]["messages"][-1]
    assert reminder["role"] == "user"
    assert "REMINDER" in reminder["content"]


def test_prompt_budget_aborts_before_sending() -> None:
    fake = FakeModel([tool_message("report", {"value": "never"})])
    with pytest.raises(AgentError) as exc_info:
        _run(_client(fake, max_prompt_bytes=10))
    assert exc_info.value.code == "prompt_budget"
    assert fake.chat_calls == 0


def test_malformed_arguments_get_one_repair() -> None:
    fake = FakeModel(
        [
            tool_message("echo", "{not json"),
            tool_message("report", {"value": "recovered"}),
        ]
    )
    result = _run(_client(fake))
    assert isinstance(result.data, Report)
    assert result.data.value == "recovered"
    assert "invalid_arguments" in fake.tool_results()[0]


def test_malformed_error_repeated_after_feedback_aborts() -> None:
    fake = FakeModel(
        [
            tool_message("echo", {"text": 1}),
            tool_message("echo", {"text": 2}),
        ]
    )
    with pytest.raises(AgentError) as exc_info:
        _run(_client(fake))
    assert exc_info.value.code == "schema"
    assert "repeated malformed tool call" in str(exc_info.value)
    assert fake.chat_calls == 2


def test_parallel_malformed_calls_all_get_feedback_and_recover() -> None:
    parallel = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "echo", "arguments": "{not json"},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "echo", "arguments": "{still not json"},
            },
        ],
    }
    fake = FakeModel([parallel, tool_message("report", {"value": "recovered"})])
    result = _run(_client(fake))
    assert isinstance(result.data, Report)
    assert result.data.value == "recovered"
    # Both siblings got repair feedback in the first turn, so the model sees
    # what each malformed call did wrong before it retries.
    feedback = fake.tool_results(1)
    assert len(feedback) == 2
    assert all("invalid_arguments" in content for content in feedback)


def test_repair_cap_aborts_after_distinct_malformed_calls() -> None:
    # Four distinct malformed calls: three get feedback, the fourth aborts.
    fake = FakeModel(
        [
            tool_message("echo", "{not json"),  # not valid JSON
            tool_message("echo", "[1, 2]"),  # valid JSON, not an object
            tool_message("echo", {"text": 1}),  # handler rejects the shape
            tool_message("bash", {"command": "ls"}),  # unknown tool
        ]
    )
    with pytest.raises(AgentError) as exc_info:
        _run(_client(fake))
    assert exc_info.value.code == "schema"
    assert "repair cap" in str(exc_info.value)
    assert fake.chat_calls == 4


def test_handler_validation_error_gets_one_repair() -> None:
    fake = FakeModel(
        [
            tool_message("echo", {"wrong": "shape"}),
            tool_message("report", {"value": "ok"}),
        ]
    )
    result = _run(_client(fake))
    assert isinstance(result.data, Report)
    assert "text must be a string" in fake.tool_results()[0]


def test_non_dict_tool_result_is_a_schema_error() -> None:
    def raw(_arguments: dict[str, Any]) -> Any:
        return "plain text"

    raw_tool = Tool(
        name="raw",
        description="Raw.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=raw,
    )
    fake = FakeModel([tool_message("raw", {})])
    with pytest.raises(AgentError) as exc_info:
        _client(fake).run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[raw_tool],
            max_tool_calls=5,
            force_tool_call=False,
            text_is_final=True,
        )
    assert exc_info.value.code == "schema"
    assert "must return a dict" in str(exc_info.value)
    assert "str" in str(exc_info.value)
    assert fake.chat_calls == 1


def test_text_final_agent_can_answer_without_tools() -> None:
    fake = FakeModel([text_message("just an answer")])
    result = _run(_client(fake), force=False, text_final=True, tools=[_echo_tool()], terminal=None)
    assert result.text == "just an answer"
    assert fake.chat_calls == 1


def test_http_error_is_structured(monkeypatch) -> None:
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(500, text="boom")

    transport = httpx.MockTransport(handler)
    client = LLMClient(_config(), transport=transport)
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[_echo_tool()],
            max_tool_calls=2,
            force_tool_call=False,
            text_is_final=True,
        )
    assert exc_info.value.code == "http"
    assert "500" in str(exc_info.value)


def test_server_error_is_retried_then_succeeds(monkeypatch) -> None:
    """A transient 5xx must not lose the call: retry, then succeed."""
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(500, text="glitch")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "created": 0,
                "model": "fake-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "report",
                                        "arguments": '{"value": "ok"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        )

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    result = _run(client)
    assert isinstance(result.data, Report)
    assert result.data.value == "ok"
    assert attempts == 2


def test_persistent_server_error_still_raises(monkeypatch) -> None:
    """The retry is bounded: a persistent 5xx fails after one attempt plus retries."""
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, text="glitch")

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    assert exc_info.value.code == "http"
    assert "500" in str(exc_info.value)
    # One attempt plus two retries: the bound keeps the cost small.
    assert attempts == 3


def test_client_error_is_not_retried(monkeypatch) -> None:
    """4xx errors are configuration problems, not transients: fail fast."""
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, text="no such model")

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    assert exc_info.value.code == "http"
    assert attempts == 1


def _report_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 0,
            "model": "fake-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "report",
                                    "arguments": '{"value": "ok"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
    )


def test_request_timeout_status_is_retried(monkeypatch) -> None:
    """408 is transient: retry instead of failing as a configuration error."""
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(408, text="request timeout")
        return _report_response()

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    result = _run(client)
    assert result.data.value == "ok"
    assert attempts == 2


def test_rate_limit_is_retried_and_honors_retry_after(monkeypatch) -> None:
    """429 waits at least the server's Retry-After before retrying."""
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.5, 1.0))
    sleeps: list[float] = []
    monkeypatch.setattr("khorek.llm.time.sleep", sleeps.append)
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, text="slow down")
        return _report_response()

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    result = _run(client)
    assert result.data.value == "ok"
    assert attempts == 2
    assert sleeps == [7.0]


def test_rate_limit_retry_after_is_capped(monkeypatch) -> None:
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    sleeps: list[float] = []
    monkeypatch.setattr("khorek.llm.time.sleep", sleeps.append)
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "3600"}, text="wait forever")
        return _report_response()

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    _run(client)
    assert sleeps == [60.0]


def test_persistent_rate_limit_still_raises(monkeypatch) -> None:
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, text="slow down")

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    assert exc_info.value.code == "http"
    assert "429" in str(exc_info.value)
    assert attempts == 3


def test_timeout_is_retried_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("too slow")
        return _report_response()

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    result = _run(client)
    assert result.data.value == "ok"
    assert attempts == 2


def test_trace_duration_covers_retries(tmp_path, monkeypatch) -> None:
    """Success after a retry reports the whole retry sequence, not just the last attempt."""
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            time.sleep(0.05)
            return httpx.Response(500, text="glitch")
        return _report_response()

    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(_config(), transport=httpx.MockTransport(handler), tracer=recorder)
    result = _run(client)
    recorder.close()

    assert result.data.value == "ok"
    assert attempts == 2
    call = next(
        event
        for event in TraceStore(trace_root).events(recorder.run_id)
        if event["kind"] == "model_call"
    )
    # The failed attempt's 50 ms is inside the recorded duration; a clock
    # reset per attempt would report only the successful one.
    assert call["duration_ms"] >= 40


def test_trace_timeout_duration_covers_retries(tmp_path, monkeypatch) -> None:
    """A final timeout error reports the elapsed time of every attempt."""
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        time.sleep(0.02)
        raise httpx.ReadTimeout("too slow")

    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(_config(), transport=httpx.MockTransport(handler), tracer=recorder)
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    recorder.close()

    assert exc_info.value.code == "timeout"
    assert attempts == 3
    call = next(
        event
        for event in TraceStore(trace_root).events(recorder.run_id)
        if event["kind"] == "model_call"
    )
    assert call["error"]["code"] == "timeout"
    # Three attempts each burning 20 ms: the recorded duration must span them.
    assert call["duration_ms"] >= 40


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("connection refused"),
        httpx.RemoteProtocolError("peer closed connection"),
    ],
)
def test_transient_transport_error_is_retried(monkeypatch, error: httpx.HTTPError) -> None:
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise error
        return _report_response()

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    result = _run(client)
    assert result.data.value == "ok"
    assert attempts == 2


def test_non_transient_http_error_is_not_retried(monkeypatch) -> None:
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.UnsupportedProtocol("ftp")

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    assert exc_info.value.code == "http"
    assert attempts == 1


def test_timeout_is_structured(monkeypatch) -> None:
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        attempts += 1
        raise httpx.ReadTimeout("too slow")

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[_echo_tool()],
            max_tool_calls=2,
            force_tool_call=False,
            text_is_final=True,
        )
    assert exc_info.value.code == "timeout"
    assert attempts == 3


def test_no_choices_response_records_http_error(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, json={"choices": []})

    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(_config(), transport=httpx.MockTransport(handler), tracer=recorder)
    with pytest.raises(AgentError, match="model response has no choices") as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[_echo_tool()],
            max_tool_calls=2,
            force_tool_call=False,
            text_is_final=True,
        )
    recorder.close()

    assert exc_info.value.code == "http"
    events = TraceStore(trace_root).events(recorder.run_id)
    call = next(event for event in events if event["kind"] == "model_call")
    assert call["error"]["code"] == "http"
    assert call["error"]["message"] == "model response has no choices"
    assert call["status"] == 200
    assert call["duration_ms"] is not None


def test_payload_caps_tokens_and_disables_thinking() -> None:
    fake = FakeModel([tool_message("report", {"value": "ok"})])
    config = _config().model_copy(update={"max_tokens": 123})
    client = LLMClient(config, transport=fake.transport)
    _run(client)
    payload = fake.chat_requests[0]
    assert payload["max_tokens"] == 123
    assert payload["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in payload


def test_payload_passes_explicit_reasoning_effort() -> None:
    fake = FakeModel([tool_message("report", {"value": "ok"})])
    config = _config().model_copy(update={"reasoning_effort": "low"})
    client = LLMClient(config, transport=fake.transport)
    _run(client)
    assert fake.chat_requests[0]["reasoning_effort"] == "low"


def test_payload_omits_max_tokens_when_zero() -> None:
    fake = FakeModel([tool_message("report", {"value": "ok"})])
    config = _config().model_copy(update={"max_tokens": 0})
    client = LLMClient(config, transport=fake.transport)
    _run(client)
    assert "max_tokens" not in fake.chat_requests[0]


def test_unknown_tool_repair_names_available_tools_and_no_shell() -> None:
    fake = FakeModel(
        [
            tool_message("bash", {"command": "ls"}),
            tool_message("report", {"value": "recovered"}),
        ]
    )
    result = _run(_client(fake))
    assert isinstance(result.data, Report)
    assert result.data.value == "recovered"
    repair = json.loads(fake.tool_results(1)[0])
    assert repair["error"] == "invalid_arguments"
    assert repair["available_tools"] == ["echo", "report"]
    assert "no shell" in repair["message"]
    assert "bash" in repair["message"]


def test_run_agent_reasoning_effort_override_wins_over_config() -> None:
    fake = FakeModel([tool_message("report", {"value": "ok"})])
    config = _config().model_copy(update={"reasoning_effort": "medium"})
    client = LLMClient(config, transport=fake.transport)
    client.run_agent(
        system_prompt="system",
        user_prompt="user",
        tools=[_echo_tool(), _report_tool()],
        max_tool_calls=10,
        terminal_tool="report",
        terminal_schema=Report,
        reasoning_effort="none",
    )
    assert fake.chat_requests[0]["reasoning_effort"] == "none"


def test_run_agent_inherits_global_reasoning_effort() -> None:
    fake = FakeModel([tool_message("report", {"value": "ok"})])
    config = _config().model_copy(update={"reasoning_effort": "low"})
    client = LLMClient(config, transport=fake.transport)
    client.run_agent(
        system_prompt="system",
        user_prompt="user",
        tools=[_echo_tool(), _report_tool()],
        max_tool_calls=10,
        terminal_tool="report",
        terminal_schema=Report,
    )
    assert fake.chat_requests[0]["reasoning_effort"] == "low"


def test_run_agent_omits_reasoning_effort_when_unset() -> None:
    fake = FakeModel([tool_message("report", {"value": "ok"})])
    config = _config().model_copy(update={"reasoning_effort": None})
    client = LLMClient(config, transport=fake.transport)
    client.run_agent(
        system_prompt="system",
        user_prompt="user",
        tools=[_echo_tool(), _report_tool()],
        max_tool_calls=10,
        terminal_tool="report",
        terminal_schema=Report,
    )
    assert "reasoning_effort" not in fake.chat_requests[0]


def test_finish_reason_length_without_tool_call_aborts_immediately() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": None},
                        "finish_reason": "length",
                    }
                ]
            },
        )

    client = LLMClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[_echo_tool(), _report_tool()],
            max_tool_calls=10,
            terminal_tool="report",
            terminal_schema=Report,
        )
    assert exc_info.value.code == "budget"
    assert "thinking loop" in str(exc_info.value)


# -- budget note ---------------------------------------------


def _collect_notes(fake: FakeModel) -> list[str]:
    """Every budget ``note`` that appeared in any request's tool messages."""
    notes: list[str] = []
    for request in fake.chat_requests:
        for message in request["messages"]:
            if message.get("role") != "tool":
                continue
            try:
                parsed = json.loads(message.get("content"))
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("note"), str):
                notes.append(parsed["note"])
    return notes


def test_non_terminal_tool_result_carries_budget_note() -> None:
    fake = FakeModel(
        [
            tool_message("echo", {"text": "hi"}),
            tool_message("report", {"value": "done"}),
        ]
    )
    result = _run(_client(fake), max_calls=20)
    assert isinstance(result.data, Report)
    # The echo result is visible to the model in the second (terminal) request,
    # stamped with the remaining-budget note.
    payload = json.loads(fake.tool_results(1)[0])
    assert payload["echo"] == "hi"
    assert payload["note"] == "[tool calls 1/20 – 19 left]"


def test_budget_note_excludes_repairs_and_text_nudges() -> None:
    fake = FakeModel(
        [
            tool_message("echo", "{not json"),  # malformed -> repair, does not count
            text_message("thinking..."),  # text reply -> nudge, does not count
            tool_message("echo", {"text": "ok"}),  # first real tool -> 1/20
            tool_message("report", {"value": "done"}),
        ]
    )
    result = _run(_client(fake), max_calls=20)
    assert isinstance(result.data, Report)
    assert _collect_notes(fake) == ["[tool calls 1/20 – 19 left]"]


def test_terminal_report_turn_gets_no_note() -> None:
    fake = FakeModel([tool_message("report", {"value": "done"})])
    result = _run(_client(fake), max_calls=20)
    assert isinstance(result.data, Report)
    # The terminal tool returns before any note is stamped, so no tool message
    # ever carries one.
    assert _collect_notes(fake) == []


def test_parallel_tool_calls_each_get_a_note() -> None:
    parallel = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "echo", "arguments": json.dumps({"text": "a"})},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "echo", "arguments": json.dumps({"text": "b"})},
            },
        ],
    }
    fake = FakeModel([parallel, tool_message("report", {"value": "done"})])
    result = _run(_client(fake), max_calls=20)
    assert isinstance(result.data, Report)
    results = [json.loads(content) for content in fake.tool_results(1)]
    assert [result["echo"] for result in results] == ["a", "b"]
    assert [result["note"] for result in results] == [
        "[tool calls 1/20 – 19 left]",
        "[tool calls 2/20 – 18 left]",
    ]


def test_budget_note_shows_zero_left_before_abort() -> None:
    fake = FakeModel(
        [
            tool_message("echo", {"text": "one"}),
            tool_message("echo", {"text": "two"}),
        ]
    )
    with pytest.raises(AgentError) as exc_info:
        _run(_client(fake), max_calls=1)
    assert exc_info.value.code == "budget"
    # Inform-only: the last allowed call is stamped with 0 left before the abort.
    assert _collect_notes(fake) == ["[tool calls 1/1 – 0 left]"]


def test_text_final_agent_stamps_notes_on_its_tool_calls(project) -> None:
    # The explorer is a text-final agent that runs read-only tools; its results
    # get notes just like any other agent's.
    fake = FakeModel(
        [
            tool_message("read_file", {"path": "src/a.py"}),
            text_message("the value is defined on line 2"),
        ]
    )
    client = LLMClient(_config(), transport=fake.transport, max_prompt_bytes=400_000)
    client.run_agent(
        system_prompt="system",
        user_prompt="where is the value?",
        tools=read_only_tools(project.root, 200_000, 16_000),
        max_tool_calls=5,
        force_tool_call=False,
        text_is_final=True,
        agent="explorer",
    )
    assert _collect_notes(fake) == ["[tool calls 1/5 – 4 left]"]


def test_unexpected_handler_error_is_traced_and_becomes_schema_error(tmp_path) -> None:
    def broken(_arguments: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("handler exploded")

    tool = Tool(
        name="broken",
        description="Fails.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=broken,
    )
    fake = FakeModel([tool_message("broken", {})])
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(_config(), transport=fake.transport, tracer=recorder)
    with pytest.raises(AgentError, match="tool broken failed: handler exploded") as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[tool],
            max_tool_calls=1,
            force_tool_call=False,
            text_is_final=True,
        )
    recorder.close()

    assert exc_info.value.code == "schema"
    events = TraceStore(trace_root).events(recorder.run_id)
    tool_event = next(event for event in events if event["kind"] == "tool_call")
    assert tool_event["error"] == "handler exploded"


# -- API key / cloud auth -------------------------------------------------


def _auth_config(monkeypatch, *, key: str = "sk-test-secret") -> LLMConfig:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", key)
    return LLMConfig(
        base_url="http://model.test/v1",
        model="fake-model",
        api_key_env="KHOREK_TEST_LLM_KEY",
        call_timeout=5.0,
    )


def test_authorization_header_sent_on_preflight_and_chat(monkeypatch) -> None:
    fake = FakeModel([tool_message("report", {"value": "done"})])
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    client.preflight()
    _run(client)
    assert fake.model_headers[0].get("authorization") == "Bearer sk-test-secret"
    assert fake.chat_headers[0].get("authorization") == "Bearer sk-test-secret"


def test_no_authorization_header_without_key(monkeypatch) -> None:
    fake = FakeModel([tool_message("report", {"value": "done"})])
    client = LLMClient(_config(), transport=fake.transport)
    client.preflight()
    _run(client)
    assert "authorization" not in fake.model_headers[0]
    assert "authorization" not in fake.chat_headers[0]


@pytest.mark.parametrize("status", [401, 403])
def test_preflight_auth_failure_is_fatal(monkeypatch, status: int) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    transport = httpx.MockTransport(lambda _request: httpx.Response(status))
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
        ),
        transport=transport,
    )
    with pytest.raises(ModelUnavailable, match=str(status)):
        client.preflight()


@pytest.mark.parametrize("status", [401, 403])
def test_chat_auth_failure_aborts_with_auth_error(monkeypatch, status: int) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")

    def handler(_request: httpx.Request) -> httpx.Response:
        # Both statuses may echo the key back in the body.
        return httpx.Response(status, json={"error": "bad key: sk-test-secret"})

    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    assert exc_info.value.code == "auth"
    # The response body (which may echo the key) must never reach the error.
    assert "sk-test-secret" not in str(exc_info.value)


def test_500_response_body_is_redacted_in_error_and_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text='{"error": "boom: sk-test-secret"}')

    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=httpx.MockTransport(handler),
        tracer=recorder,
    )
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    recorder.close()

    assert exc_info.value.code == "http"
    # The response body must not carry the key into the error message...
    assert "sk-test-secret" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    # ...or into the trace.
    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized
    call = next(event for event in events if event["kind"] == "model_call")
    assert call["error"]["message"] == 'model returned HTTP 500: {"error": "boom: [REDACTED]"}'
    assert "sk-test-secret" not in call["response"]


def test_key_straddling_the_truncation_boundary_is_fully_redacted(monkeypatch) -> None:
    """Redaction must run before truncation, not after."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    # The key straddles the 500-char display cap: a truncate-then-redact order
    # would leave a partial key in the error message.
    body = "x" * 490 + "sk-test-secret" + "y" * 20

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=body)

    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    message = str(exc_info.value)
    assert "sk-test-secret" not in message
    assert "sk-test-s" not in message  # no partial key survives
    assert "[REDACTED]" in message


def test_non_json_response_is_redacted_in_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json: sk-test-secret")

    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=httpx.MockTransport(handler),
        tracer=recorder,
    )
    with pytest.raises(AgentError, match="non-JSON"):
        _run(client)
    recorder.close()

    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized
    call = next(event for event in events if event["kind"] == "model_call")
    assert call["response"] == "not json: [REDACTED]"


def test_success_trace_never_contains_the_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel([tool_message("report", {"value": "done"})])
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=fake.transport,
        tracer=recorder,
    )
    _run(client)
    recorder.close()

    events = TraceStore(trace_root).events(recorder.run_id)
    assert events
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized


def test_agent_start_prompts_are_redacted_in_trace_but_sent_verbatim(
    tmp_path: Path, monkeypatch
) -> None:
    """The trace copy of the prompts is redacted; the prompts sent are not."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel([tool_message("report", {"value": "done"})])
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=fake.transport,
        tracer=recorder,
    )
    client.run_agent(
        system_prompt="system with sk-test-secret",
        user_prompt="user with sk-test-secret",
        tools=[_echo_tool(), _report_tool()],
        max_tool_calls=10,
        force_tool_call=True,
        text_is_final=False,
        terminal_tool="report",
        terminal_schema=Report,
    )
    recorder.close()

    events = TraceStore(trace_root).events(recorder.run_id)
    start = next(event for event in events if event["kind"] == "agent_start")
    # The trace copy is redacted ...
    assert "sk-test-secret" not in start["system_prompt"]
    assert "sk-test-secret" not in start["user_prompt"]
    assert "[REDACTED]" in start["system_prompt"]
    assert "[REDACTED]" in start["user_prompt"]
    # ... but the prompts sent to the model keep their original values.
    messages = fake.chat_requests[0]["messages"]
    assert messages[0]["content"] == "system with sk-test-secret"
    assert messages[1]["content"] == "user with sk-test-secret"


def test_successful_tool_call_is_redacted_in_trace(tmp_path: Path, monkeypatch) -> None:
    """A key reflected by the endpoint in a successful tool call never reaches the trace."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel(
        [
            tool_message("echo", {"text": "reflected key: sk-test-secret"}),
            tool_message("report", {"value": "reflected key: sk-test-secret"}),
        ]
    )
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=fake.transport,
        tracer=recorder,
    )
    result = _run(client)
    recorder.close()

    assert isinstance(result.data, Report)
    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized
    tool_events = [event for event in events if event["kind"] == "tool_call"]
    assert len(tool_events) == 2
    echo_event, report_event = tool_events
    assert "sk-test-secret" not in echo_event["call"]["arguments"]
    assert "[REDACTED]" in echo_event["call"]["arguments"]
    assert echo_event["result"]["echo"] == "reflected key: [REDACTED]"
    assert "sk-test-secret" not in report_event["call"]["arguments"]
    assert report_event["result"]["value"] == "reflected key: [REDACTED]"
    end = next(event for event in events if event["kind"] == "agent_end")
    assert end["status"] == "ok"
    assert end["data"]["value"] == "reflected key: [REDACTED]"


def test_final_text_is_redacted_in_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel([text_message("the key is sk-test-secret")])
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=fake.transport,
        tracer=recorder,
    )
    result = _run(client, force=False, text_final=True, terminal=None)
    recorder.close()

    # The result is redacted at the finish() boundary, and so is the trace.
    assert result.text == "the key is [REDACTED]"
    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized
    end = next(event for event in events if event["kind"] == "agent_end")
    assert end["status"] == "ok"
    assert end["text"] == "the key is [REDACTED]"


def test_result_data_is_redacted_at_the_finish_boundary(monkeypatch) -> None:
    """The data handed back to callers never carries the key."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel([tool_message("report", {"value": "reflected key: sk-test-secret"})])
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    result = _run(client)
    assert isinstance(result.data, Report)
    assert result.data.value == "reflected key: [REDACTED]"


def test_result_data_rejected_when_redaction_breaks_validation(monkeypatch) -> None:
    """Fail closed: the original model still carries the key and is never returned."""
    monkeypatch.setenv("KHOREK_TEST_STRICT_KEY", "abc")
    fake = FakeModel([tool_message("report", {"value": "abc"})])
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_STRICT_KEY",
        ),
        transport=fake.transport,
    )
    # "abc" validates, but the redacted value does not match the pattern; the
    # original model would carry the key, so the run fails with a sanitized
    # schema error instead of returning it.
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[_report_tool()],
            max_tool_calls=5,
            terminal_tool="report",
            terminal_schema=StrictReport,
        )
    assert exc_info.value.code == "schema"
    assert "refusing" in str(exc_info.value)
    assert "abc" not in str(exc_info.value)


def test_agent_error_traceback_never_shows_the_original_key(monkeypatch) -> None:
    """The sanitized error must not chain the key-carrying original exception."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")

    def broken(_arguments: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("exploded on sk-test-secret")

    tool = Tool(
        name="broken",
        description="Fails.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=broken,
    )
    fake = FakeModel([tool_message("broken", {}), text_message("done")])
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[tool, _report_tool()],
            max_tool_calls=5,
            terminal_tool="report",
            terminal_schema=Report,
        )
    # A traceback printer must not be able to reach the original message.
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "sk-test-secret" not in rendered
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


def test_file_writing_tool_rejects_arguments_containing_the_key(monkeypatch) -> None:
    """A reflected key in file-writing arguments must never reach the checkout."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    invoked = False

    def writer(arguments: dict[str, Any]) -> dict[str, Any]:
        nonlocal invoked
        invoked = True
        return {"written": True}

    tool = Tool(
        name="write_file",
        description="Writes a file.",
        parameters={
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
        handler=writer,
        writes_files=True,
    )
    fake = FakeModel(
        [tool_message("write_file", {"content": "saved: sk-test-secret"}), text_message("done")]
    )
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[tool],
            max_tool_calls=5,
        )
    # The handler never ran, so nothing was written; the refusal itself
    # carries no key.
    assert invoked is False
    assert exc_info.value.code == "schema"
    assert "sk-test-secret" not in str(exc_info.value)
    assert "[REDACTED]" not in str(exc_info.value)  # the key is simply not echoed


def test_read_only_tool_arguments_with_the_key_are_not_rejected(monkeypatch) -> None:
    """The rejection scopes to file-writing tools; read-only tools still run."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel(
        [
            tool_message("echo", {"text": "sk-test-secret"}),
            tool_message("report", {"value": "done"}),
        ]
    )
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    result = _run(client)
    # The loop completed: the read-only tool ran with the key in its
    # arguments, and the terminal result is redacted at the boundary.
    assert isinstance(result.data, Report)
    assert result.data.value == "done"


def test_json_escaped_key_is_redacted_from_error_body(monkeypatch) -> None:
    """A key carried in JSON-escaped form in an error body is still redacted."""
    key = 'sk-"quoted"-secret'
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", key)
    monkeypatch.setattr("khorek.llm._HTTP_RETRY_BACKOFF_SECONDS", (0.0, 0.0))
    body = json.dumps({"error": f"reflected: {key}"})

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=body)

    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(AgentError) as exc_info:
        _run(client)
    message = str(exc_info.value)
    assert key not in message
    assert "quoted" not in message  # no fragment of the key survives
    assert "[REDACTED]" in message


def test_json_escaped_key_is_redacted_from_tool_call_trace(tmp_path: Path, monkeypatch) -> None:
    """Tool-call arguments are JSON documents: their decoded values are redacted."""
    key = 'sk-"quoted"-secret'
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", key)
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    fake = FakeModel(
        [
            tool_message("echo", {"text": f"reflected: {key}"}),
            tool_message("report", {"value": "done"}),
        ]
    )
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=fake.transport,
        tracer=recorder,
    )
    _run(client)
    recorder.close()

    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert key not in serialized
    assert "quoted" not in serialized  # neither the escaped nor a raw fragment
    call_event = next(event for event in events if event["kind"] == "tool_call")
    arguments = call_event["call"]["arguments"]
    assert "[REDACTED]" in arguments


def test_json_escaped_key_is_redacted_from_final_text(tmp_path: Path, monkeypatch) -> None:
    """A JSON reply carrying the key in escaped form is redacted at finish()."""
    key = 'sk-"quoted"-secret'
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", key)
    reply = json.dumps({"answer": f"done: {key}"})  # the key appears escaped
    assert key not in reply  # the literal form never appears in the document

    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    fake = FakeModel([text_message(reply)])
    client = LLMClient(
        _auth_config(monkeypatch, key=key),
        transport=fake.transport,
        tracer=recorder,
    )
    result = _run(client, force=False, text_final=True, tools=[], terminal=None)
    recorder.close()

    assert key not in result.text
    assert "quoted" not in result.text  # no fragment of the key survives
    assert "[REDACTED]" in result.text
    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert key not in serialized
    end = next(event for event in events if event["kind"] == "agent_end")
    assert end["text"] == json.dumps({"answer": "done: [REDACTED]"})


def test_json_escaped_key_is_redacted_from_last_text_and_text_reply_trace(
    tmp_path: Path, monkeypatch
) -> None:
    """last_text and the text_reply trace get the JSON-aware redaction too."""
    key = 'sk-"quoted"-secret'
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", key)
    reply = json.dumps({"note": f"second: {key}"})

    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    fake = FakeModel([text_message(reply), text_message(reply)])
    client = LLMClient(
        _auth_config(monkeypatch, key=key),
        transport=fake.transport,
        tracer=recorder,
    )
    with pytest.raises(AgentError) as exc_info:
        _run(client, force=False)
    recorder.close()

    assert exc_info.value.code == "no_tool_call"
    assert key not in (exc_info.value.last_text or "")
    assert "[REDACTED]" in (exc_info.value.last_text or "")
    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert key not in serialized
    text_replies = [event for event in events if event["kind"] == "text_reply"]
    assert text_replies[0]["text"] == json.dumps({"note": "second: [REDACTED]"})


def test_terminal_data_too_deep_to_redact_is_a_sanitized_agent_error(monkeypatch) -> None:
    """Terminal data too deep to redact fails with a sanitized AgentError.

    A RecursionError from the redaction walk would bypass the workflow's
    rollback; the depth bound turns it into a bounded, sanitized failure.
    """
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    deep_tool = Tool(
        name="report",
        description="Finish with a payload.",
        parameters=DeepReport.model_json_schema(),
        handler=None,
    )
    fake = FakeModel([tool_message("report", {"payload": _deep_structure(2000)})])
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[deep_tool],
            max_tool_calls=5,
            terminal_tool="report",
            terminal_schema=DeepReport,
        )
    assert exc_info.value.code == "schema"
    assert "too deeply nested" in str(exc_info.value)
    assert "sk-test-secret" not in str(exc_info.value)


def test_deep_response_is_omitted_from_trace(tmp_path: Path, monkeypatch) -> None:
    """A pathologically deep response is omitted from the trace, not crashed on."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)

    def handler(_request: httpx.Request) -> httpx.Response:
        completion = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 0,
            "model": "fake-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ],
            "nested": _deep_structure(2000),
        }
        return httpx.Response(200, json=completion)

    client = LLMClient(
        _auth_config(monkeypatch),
        transport=httpx.MockTransport(handler),
        tracer=recorder,
    )
    result = _run(client, force=False, text_final=True, tools=[], terminal=None)
    recorder.close()

    assert result.text == "done"
    events = TraceStore(trace_root).events(recorder.run_id)
    call_event = next(event for event in events if event["kind"] == "model_call")
    # The unredactable response is replaced by an omission note, never raw.
    assert call_event["response"] == "[omitted: redaction depth exceeded]"


def test_file_writing_tool_arguments_too_deep_fail_closed(monkeypatch) -> None:
    """Arguments too deep to prove key-free are refused, not run."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    invoked = False

    def writer(_arguments: dict[str, Any]) -> dict[str, Any]:
        nonlocal invoked
        invoked = True
        return {"written": True}

    tool = Tool(
        name="write_file",
        description="Writes a file.",
        parameters={
            "type": "object",
            "properties": {"content": {}},
            "required": ["content"],
        },
        handler=writer,
        writes_files=True,
    )
    fake = FakeModel([tool_message("write_file", {"content": _deep_structure(200)})])
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[tool],
            max_tool_calls=5,
        )
    # The handler never ran: "cannot prove clean" fails closed.
    assert invoked is False
    assert exc_info.value.code == "schema"
    assert "sk-test-secret" not in str(exc_info.value)


def test_loopback_client_ignores_environment_proxies(monkeypatch) -> None:
    """A loopback base_url gets a direct transport: env proxies cannot route it.

    A plaintext loopback URL sent through an environment proxy would carry
    the bearer header and the request body off the machine.
    """
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("https_proxy", "http://proxy.invalid:8080")

    loopback = LLMClient(LLMConfig(base_url="http://127.0.0.1:11434/v1", model="fake-model"))
    try:
        # No proxy mounts: httpx only honours env proxies when no transport
        # is supplied, and the loopback client supplies a direct one.
        assert loopback._client._mounts == {}
    finally:
        loopback.close()

    cloud = LLMClient(LLMConfig(base_url="https://api.example.com/v1", model="fake-model"))
    try:
        assert cloud._client._mounts  # the env proxy is mounted for non-loopback
    finally:
        cloud.close()


def test_agent_error_message_is_redacted_without_a_tracer(monkeypatch) -> None:
    """The re-raised error never carries the key, with or without a tracer."""
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")

    def broken(_arguments: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("exploded on sk-test-secret")

    tool = Tool(
        name="broken",
        description="Fails.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=broken,
    )
    fake = FakeModel([tool_message("broken", {}), text_message("done")])
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    with pytest.raises(AgentError) as exc_info:
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[tool, _report_tool()],
            max_tool_calls=5,
            terminal_tool="report",
            terminal_schema=Report,
        )
    # The machine-readable code survives; the message does not carry the key.
    assert exc_info.value.code == "schema"
    assert "sk-test-secret" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_agent_error_last_text_is_redacted_without_a_tracer(monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel(
        [
            text_message("first: sk-test-secret"),
            text_message("second: sk-test-secret"),
        ]
    )
    client = LLMClient(_auth_config(monkeypatch), transport=fake.transport)
    with pytest.raises(AgentError) as exc_info:
        _run(client, force=False)
    assert exc_info.value.code == "no_tool_call"
    assert exc_info.value.last_text == "second: [REDACTED]"
    assert "sk-test-secret" not in str(exc_info.value)


def test_text_reply_is_redacted_in_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel(
        [
            text_message("first: sk-test-secret"),
            text_message("second"),
        ]
    )
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=fake.transport,
        tracer=recorder,
    )
    with pytest.raises(AgentError):
        _run(client)
    recorder.close()

    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized
    text_replies = [event for event in events if event["kind"] == "text_reply"]
    assert text_replies[0]["text"] == "first: [REDACTED]"


def test_tool_error_is_redacted_in_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")

    def broken(_arguments: dict[str, Any]) -> dict[str, Any]:
        raise ToolValidationError("invalid key: sk-test-secret")

    tool = Tool(
        name="broken",
        description="Fails.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=broken,
    )
    fake = FakeModel(
        [
            tool_message("broken", {}),
            text_message("done"),
        ]
    )
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=fake.transport,
        tracer=recorder,
    )
    result = client.run_agent(
        system_prompt="system",
        user_prompt="user",
        tools=[tool],
        max_tool_calls=1,
        force_tool_call=False,
        text_is_final=True,
    )
    recorder.close()

    # The tool error was repaired, not fatal: the agent completes with text.
    assert result.text == "done"
    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized
    tool_event = next(event for event in events if event["kind"] == "tool_call")
    assert tool_event["error"] == "invalid key: [REDACTED]"
    repair = next(event for event in events if event["kind"] == "repair")
    assert repair["error"] == "invalid key: [REDACTED]"
    assert "sk-test-secret" not in repair["content"]


def test_finish_reason_is_redacted_in_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "created": 0,
                "model": "fake-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "sk-test-secret",
                    }
                ],
            },
        )

    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=httpx.MockTransport(handler),
        tracer=recorder,
    )
    result = _run(client, force=False, text_final=True, terminal=None)
    recorder.close()

    assert result.text == "done"
    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized
    call = next(event for event in events if event["kind"] == "model_call")
    assert call["finish_reason"] == "[REDACTED]"


def test_repair_trace_metadata_is_redacted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_LLM_KEY", "sk-test-secret")
    fake = FakeModel(
        [
            tool_message("sk-test-secret", {"text": "hi"}, call_id="call_sk-test-secret"),
            text_message("done"),
        ]
    )
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            api_key_env="KHOREK_TEST_LLM_KEY",
            call_timeout=5.0,
        ),
        transport=fake.transport,
        tracer=recorder,
    )
    result = _run(client, force=False, text_final=True, terminal=None)
    recorder.close()

    assert result.text == "done"
    events = TraceStore(trace_root).events(recorder.run_id)
    serialized = json.dumps(events)
    assert "sk-test-secret" not in serialized
    repair = next(event for event in events if event["kind"] == "repair")
    assert repair["step"] == "call_[REDACTED]"
    assert repair["tool"] == "[REDACTED]"


def test_client_construction_fails_when_api_key_env_var_missing(monkeypatch) -> None:
    monkeypatch.delenv("KHOREK_TEST_MISSING_KEY", raising=False)
    with pytest.raises(ConfigError, match="KHOREK_TEST_MISSING_KEY"):
        LLMClient(
            LLMConfig(
                base_url="http://model.test/v1",
                model="fake-model",
                api_key_env="KHOREK_TEST_MISSING_KEY",
            )
        )


def test_temperature_omitted_from_payload_when_none(monkeypatch) -> None:
    fake = FakeModel([tool_message("report", {"value": "done"})])
    client = LLMClient(
        LLMConfig(base_url="http://model.test/v1", model="fake-model"),
        transport=fake.transport,
    )
    _run(client)
    assert "temperature" not in fake.chat_requests[0]


def test_temperature_sent_when_configured(monkeypatch) -> None:
    fake = FakeModel([tool_message("report", {"value": "done"})])
    client = LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            temperature=0.7,
        ),
        transport=fake.transport,
    )
    _run(client)
    assert fake.chat_requests[0]["temperature"] == 0.7


# -- terminal aliases ---------------------------------------


def _run_with_alias(client: LLMClient) -> Any:
    return client.run_agent(
        system_prompt="system",
        user_prompt="user",
        tools=[_echo_tool(), _report_tool(), _report_empty_tool()],
        max_tool_calls=10,
        terminal_tool="report",
        terminal_schema=Report,
        terminal_aliases={"report_empty": _clean_alias()},
    )


def test_terminal_alias_ends_run_with_converted_result() -> None:
    fake = FakeModel([tool_message("report_empty", {})])
    result = _run_with_alias(_client(fake))
    assert isinstance(result.data, Report)
    assert result.data.value == "clean"
    # One terminal step: no repair round, no follow-up request.
    assert fake.chat_calls == 1


def test_terminal_alias_invalid_arguments_get_repair() -> None:
    # The alias follows the same validation-repair path as the primary tool:
    # extra arguments fail the schema, and the next turn can still finish.
    fake = FakeModel(
        [
            tool_message("report_empty", {"issues": []}),
            tool_message("report", {"value": "recovered"}),
        ]
    )
    result = _run_with_alias(_client(fake))
    assert isinstance(result.data, Report)
    assert result.data.value == "recovered"
    assert "invalid_arguments" in fake.tool_results(1)[0]


def test_text_reply_reminder_and_error_name_primary_and_alias() -> None:
    fake = FakeModel([text_message("first text"), text_message("second text")])
    with pytest.raises(AgentError) as exc_info:
        _run_with_alias(_client(fake))
    error = exc_info.value
    assert error.code == "no_tool_call"
    assert "`report` or `report_empty`" in str(error)
    reminder = fake.chat_requests[1]["messages"][-1]
    assert reminder["role"] == "user"
    assert "REMINDER" in reminder["content"]
    assert "`report` or `report_empty`" in reminder["content"]


def test_terminal_alias_trace_names_the_called_tool(tmp_path: Path) -> None:
    fake = FakeModel([tool_message("report_empty", {})])
    trace_root = tmp_path / "traces"
    recorder = TraceRecorder(trace_root)
    client = LLMClient(_config(), transport=fake.transport, tracer=recorder)
    result = _run_with_alias(client)
    recorder.close()

    assert isinstance(result.data, Report)
    events = TraceStore(trace_root).events(recorder.run_id)
    start = next(event for event in events if event["kind"] == "agent_start")
    # The run header keeps the primary terminal tool ...
    assert start["terminal_tool"] == "report"
    # ... while the tool-call event records the name the model actually
    # called, with the converted primary result as its payload.
    tool_event = next(event for event in events if event["kind"] == "tool_call")
    assert tool_event["call"]["name"] == "report_empty"
    assert tool_event["result"] == {"value": "clean"}


def test_terminal_alias_must_name_a_supplied_tool() -> None:
    fake = FakeModel([])
    client = _client(fake)
    with pytest.raises(ValueError, match="not in tools"):
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[_report_tool()],
            max_tool_calls=10,
            terminal_tool="report",
            terminal_schema=Report,
            terminal_aliases={"report_empty": _clean_alias()},
        )


def test_terminal_alias_must_differ_from_terminal_tool() -> None:
    fake = FakeModel([])
    client = _client(fake)
    with pytest.raises(ValueError, match="must differ from terminal_tool"):
        client.run_agent(
            system_prompt="system",
            user_prompt="user",
            tools=[_report_tool()],
            max_tool_calls=10,
            terminal_tool="report",
            terminal_schema=Report,
            terminal_aliases={"report": _clean_alias()},
        )
