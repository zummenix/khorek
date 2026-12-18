"""Prompt contents: the aspect prompt steers both terminal tools."""

from __future__ import annotations

from khorek.prompts import default_prompt

# Prompts that predate the no-issues alias; each keeps naming its own
# terminal tool (or stays text-final) and must never mention the alias.
_OTHER_PROMPTS = {
    "explorer": None,
    "fixer": "report_fix_result",
    "reviewer": "report_review",
    "aspect_revalidate": "report_revalidation",
}


def test_aspect_prompt_names_both_terminal_tools() -> None:
    prompt = default_prompt("aspect")
    assert "report_issues" in prompt
    assert "report_no_issues" in prompt
    # A clean result is steered to report_no_issues, never to an empty-list
    # report_issues call.
    assert '{"issues": []}' not in prompt
    assert "empty list" not in prompt


def test_other_prompts_are_unchanged() -> None:
    for name, terminal in _OTHER_PROMPTS.items():
        prompt = default_prompt(name)
        assert "report_no_issues" not in prompt
        if terminal is not None:
            assert terminal in prompt
