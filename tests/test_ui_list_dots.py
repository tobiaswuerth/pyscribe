import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ui_bulk_checks import press, select_all, transcribed
from ui_checks import list_dots
from ui_harness import Env, add_run, echo_play, hang_play, page_env, select_run, until

from pyscribe.ui.control.stages import SUMMARIZE, TRANSCRIBE


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


@pytest.fixture
async def hanging(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, hang_play):
        yield e


async def test_a_summary_pressed_shows_in_the_list_at_once(env: Env) -> None:
    env.summarizer.hold = threading.Event()
    run_id = transcribed(env, 2)
    await select_run(env, run_id)

    env.user.find(marker=f"summarize:{run_id}").click()

    await until(env, env.summarizer.started.is_set)
    await until(env, lambda: list_dots(env, run_id)[SUMMARIZE] == "running")
    env.summarizer.hold.set()
    await until(env, lambda: list_dots(env, run_id)[SUMMARIZE] == "done")


async def test_summarizing_several_shows_each_of_them_waiting_in_the_list(env: Env) -> None:
    env.summarizer.hold = threading.Event()
    first, second = transcribed(env, 1), transcribed(env, 2)
    await select_all(env, [first, second])

    await press(env, "bulk-summarize")

    await until(env, env.summarizer.started.is_set)
    await until(
        env, lambda: [list_dots(env, r)[SUMMARIZE] for r in (first, second)] == ["running"] * 2
    )
    env.summarizer.hold.set()
    await until(
        env, lambda: [list_dots(env, r)[SUMMARIZE] for r in (first, second)] == ["done"] * 2
    )


async def test_a_transcription_pressed_shows_in_the_list_at_once(hanging: Env) -> None:
    run_id = add_run(hanging, 2, audio=100).id
    await select_run(hanging, run_id)

    hanging.user.find(marker=f"transcribe:{run_id}").click()

    await until(hanging, lambda: list_dots(hanging, run_id)[TRANSCRIBE] == "running")
