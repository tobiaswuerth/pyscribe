"""Choosing in the settings what writes the summaries, and seeing it on the Summarize button."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_bulk_checks import select_all, transcribed
from ui_checks import hint, open_settings
from ui_harness import Env, echo_play, element_of, has_marker, page_env, settle

from pyscribe.domain.summaries import SummaryChoice, SummaryTool


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def _choose_tool(env: Env, tool: SummaryTool) -> None:
    element_of(env.user, "summary-tool", ui.select).set_value(tool)
    await settle()


async def _enter(env: Env, marker: str, text: str) -> None:
    field = env.user.find(marker=marker)
    field.clear().type(text).trigger("keydown.enter")
    await settle()


async def test_claude_code_is_chosen_with_its_model_and_says_so(env: Env) -> None:
    await open_settings(env)

    assert element_of(env.user, "summary-tool", ui.select).value == "claude"
    assert has_marker(env.user, "summary-model")
    assert not has_marker(env.user, "summary-tool-model")
    await env.user.should_see("every tool off")


async def test_another_tool_and_its_model_are_chosen_and_kept(env: Env) -> None:
    await open_settings(env)

    await _choose_tool(env, "pi")
    assert not has_marker(env.user, "summary-model")
    await _enter(env, "summary-tool-model", "anthropic/sonnet")

    assert env.controller.summaries.choice == SummaryChoice(tool="pi", model="anthropic/sonnet")
    assert env.settings_store.load().summary_tool == "pi"
    await env.user.should_see("every tool, extension, skill and context file off")


async def test_codex_is_flagged_as_running_in_its_read_only_sandbox(env: Env) -> None:
    await open_settings(env)

    await _choose_tool(env, "codex")

    await env.user.should_see("read-only sandbox")


async def test_a_model_name_with_other_characters_is_refused_and_not_kept(env: Env) -> None:
    await open_settings(env)
    await _choose_tool(env, "codex")

    await _enter(env, "summary-tool-model", "gpt & calc")

    assert env.user.notify.contains("model name")
    assert env.controller.summaries.choice == SummaryChoice(tool="codex")
    assert element_of(env.user, "summary-tool-model", ui.input).value == "gpt & calc"


async def test_the_users_own_command_is_entered_with_its_warning(env: Env) -> None:
    await open_settings(env)

    await _choose_tool(env, "custom")
    await env.user.should_see("standard input")
    await env.user.should_see("cannot use tools")
    await _enter(env, "summary-command", "my-summarizer --fast")

    assert env.controller.summaries.choice == SummaryChoice(
        tool="custom", command="my-summarizer --fast"
    )


async def test_a_command_with_an_open_quote_is_refused_and_stays_for_correcting(
    env: Env,
) -> None:
    await open_settings(env)
    await _choose_tool(env, "custom")

    await _enter(env, "summary-command", 'my-summarizer --opt="a b')

    assert env.user.notify.contains("close every quote")
    assert env.controller.summaries.choice == SummaryChoice(tool="custom")
    field = element_of(env.user, "summary-command", ui.input)
    assert field.value == 'my-summarizer --opt="a b'


async def test_the_summarize_button_names_what_writes_the_summary(env: Env) -> None:
    env.controller.summaries.set_tool("openclaw")
    env.controller.summaries.set_tool_model("ollama/qwen3")
    run_id = transcribed(env, 2)

    await select_all(env, [run_id])

    assert "OpenClaw (ollama/qwen3)" in hint(env.user, f"summarize:{run_id}")
