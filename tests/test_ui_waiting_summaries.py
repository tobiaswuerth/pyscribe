import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from fake_core import Script
from ui_checks import recorded_again
from ui_harness import (
    Env,
    echo_play,
    hang_play,
    hides,
    page_env,
    sees,
    transcribed_recording,
    until,
)

from pyscribe.domain.jobs import JobState
from pyscribe.engine.api import EngineRequest
from pyscribe.summary.prompt import Notes


def _hanging_third() -> Callable[[EngineRequest], Script]:
    plays = 0

    def play(request: EngineRequest) -> Script:
        nonlocal plays
        plays += 1
        return hang_play(request) if plays == 3 else echo_play(request)

    return play


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


@pytest.fixture
async def hanging_third(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, _hanging_third()):
        yield e


async def _one_waiting_behind_the_first(env: Env) -> tuple[threading.Event, str, str]:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = first_written = threading.Event()
    first = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    waiting = await recorded_again(env)
    env.summarizer.hold = None
    return first_written, first, waiting


def _all_done(env: Env, first: str) -> bool:
    written = env.store.load_notes(first).summary is not None
    return written and env.controller.automatic.summarizing is None


async def test_the_summaries_that_wait_are_written_in_the_order_of_their_transcriptions(
    env: Env,
) -> None:
    written: list[str] = []
    env.controller.summaries.when_written(written.append)
    first_written, first, second = await _one_waiting_behind_the_first(env)
    third = await recorded_again(env)

    first_written.set()

    await until(env, lambda: len(written) == 3)
    assert written == [first, second, third]


async def test_a_summary_written_by_hand_while_the_automatic_one_waited_is_kept(env: Env) -> None:
    first_written, first, waiting = await _one_waiting_behind_the_first(env)
    env.summarizer.notes = Notes("Budget", "Von Hand angestoßen.")
    await sees(env.user, marker=f"summarize:{waiting}")

    env.user.find(marker=f"summarize:{waiting}").click()
    await until(env, lambda: env.store.load_notes(waiting).summary is not None)
    env.summarizer.notes = Notes("Budget", "Automatisch.")
    first_written.set()

    await until(env, lambda: _all_done(env, first))
    summary = env.store.load_notes(waiting).summary
    assert summary is not None
    assert summary.markdown == "Von Hand angestoßen."
    assert len(env.summarizer.calls) == 2


async def test_a_summary_whose_turn_comes_while_its_recording_is_transcribed_again_is_no_failure(
    hanging_third: Env,
) -> None:
    env = hanging_third
    first_written, first, waiting = await _one_waiting_behind_the_first(env)
    env.controller.actions.transcribe(waiting)
    first_written.set()
    await until(env, lambda: _all_done(env, first))

    env.controller.actions.abort(waiting)

    await until(
        env,
        lambda: (s := env.jobs.watch.status(waiting)) is not None and s.state is JobState.CANCELLED,
    )
    assert env.controller.automatic.problem(waiting, None) is None
    await hides(env.user, "The automatic summary failed")
    assert len(env.summarizer.calls) == 1
