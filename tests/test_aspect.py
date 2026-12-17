"""Aspect agent: terminal tools and user-prompt contents."""

from __future__ import annotations

from pathlib import Path

from khorek.agents.aspect import AspectAgent
from khorek.config import AspectAgentConfig, AspectConfig, DefaultsConfig, LLMConfig
from khorek.db import Issue
from khorek.llm import LLMClient
from tests.conftest import FakeModel, make_project, tool_message


def _client(fake: FakeModel) -> LLMClient:
    return LLMClient(
        LLMConfig(
            base_url="http://model.test/v1",
            model="fake-model",
            reasoning_effort="none",
            temperature=0.0,
            call_timeout=10.0,
        ),
        transport=fake.transport,
    )


def _aspect() -> AspectConfig:
    return AspectConfig(
        id="comments",
        prompt="Find comments that are inconsistent with the code.",
        files=["src/"],
    )


def _issue() -> Issue:
    return Issue(
        id=7,
        aspect_id="comments",
        path="src/a.py",
        description="the comment is inconsistent",
        line_start=1,
        line_end=1,
        severity="high",
        retry_count=0,
        last_error=None,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )


def _agent(client: LLMClient, root: Path) -> AspectAgent:
    return AspectAgent(
        client,
        project_root=root,
        config=AspectAgentConfig(),
        defaults=DefaultsConfig(),
    )


def test_review_prompt_carries_the_project_layout(tmp_path: Path) -> None:
    project = make_project(tmp_path / "project", files={"src/a.py": "one\ntwo\nthree\n"})
    fake = FakeModel([tool_message("report_issues", {"issues": []})])
    client = _client(fake)
    try:
        agent = _agent(client, project.root)
        agent.review(aspect=_aspect(), path="src/a.py", content="one\ntwo\nthree\n")
    finally:
        client.close()

    user_prompt = fake.chat_requests[0]["messages"][1]["content"]
    assert "Project layout:" in user_prompt
    assert "- src/" in user_prompt


def test_revalidate_prompt_carries_the_project_layout(tmp_path: Path) -> None:
    project = make_project(tmp_path / "project", files={"src/a.py": "one\ntwo\nthree\n"})
    fake = FakeModel([tool_message("report_revalidation", {"results": []})])
    client = _client(fake)
    try:
        agent = _agent(client, project.root)
        agent.revalidate(
            aspect=_aspect(),
            path="src/a.py",
            content="one\ntwo\nthree\n",
            issues=[_issue()],
        )
    finally:
        client.close()

    user_prompt = fake.chat_requests[0]["messages"][1]["content"]
    assert "Project layout:" in user_prompt
    assert "- src/" in user_prompt
