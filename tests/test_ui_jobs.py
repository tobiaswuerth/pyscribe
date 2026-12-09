"""Transcription jobs and imports on the page: progress, failure, abort and saved audio."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing.user import User
from ui_harness import (
    MIC,
    Env,
    add_run,
    echo_play,
    element_of,
    hang_play,
    has_marker,
    label_texts,
    page_env,
    select_run,
    settle,
    start_recording,
    transcribed_recording,
    until,
)

from pyscribe.domain.errors import describe
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.engine.api import EngineEvent, EngineRequest, Failed, Progress


def _boom(request: EngineRequest) -> list[EngineEvent]:
    del request
    return [Failed(describe(RuntimeError("Grafikkarte überhitzt")))]


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


@pytest.fixture
async def hanging_env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, hang_play):
        yield e


async def test_abort_running_transcription(hanging_env: Env) -> None:
    env = hanging_env
    user = env.user
    env.controller.transcription.set_auto_transcribe(enabled=False)
    await start_recording(env)
    await user.should_see("REC")
    run_id = env.controller.recording.status().run_id
    assert run_id is not None
    user.find(marker="stop").click()
    await settle()
    await user.should_see("Recorded")

    user.find(marker=f"transcribe:{run_id}").click()
    await settle()
    await until(lambda: (s := env.jobs.watch.status(run_id)) is not None and s.stage == "Hanging")
    await user.should_see(marker=f"abort:{run_id}")
    user.find(marker=f"abort:{run_id}").click()
    await settle()

    await until(
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.CANCELLED
    )
    await user.should_see("Aborted")


async def test_entry_can_be_transcribed_again_with_another_model(env: Env) -> None:
    run_id = await transcribed_recording(env)

    env.user.find(marker=f"transcribe-with:{run_id}:multilingual-large-v3").click()
    await settle()

    await until(
        lambda: (
            (s := env.jobs.watch.status(run_id)) is not None
            and (s.state, s.model) == (JobState.DONE, "multilingual-large-v3")
        )
    )
    assert env.controller.settings.transcription.options.model == "german-turbo"


@pytest.fixture
async def failing_env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, _boom):
        yield e


async def test_a_failed_transcription_shows_its_error(failing_env: Env) -> None:
    env = failing_env
    run_id = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())

    env.user.find(marker="stop").click()
    await settle()

    await until(
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.FAILED
    )
    await env.user.should_see(marker=f"error:{run_id}")
    await env.user.should_see("Grafikkarte überhitzt")
    await env.user.should_see("Failed")


async def test_progress_stays_put_when_the_job_list_is_empty_for_a_moment(
    hanging_env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = hanging_env
    run_id = await start_recording(env)
    env.user.find(marker="stop").click()
    await settle()
    await until(lambda: (s := env.jobs.watch.status(run_id)) is not None and s.stage == "Hanging")
    await env.user.should_see("Hanging")

    monkeypatch.setattr(env.controller.runs, "statuses", dict)
    await env.page.tick()
    await settle()

    await env.user.should_see("Hanging")
    env.user.find(marker=f"abort:{run_id}").click()
    await settle()


def _progress_bars(user: User) -> int:
    return len(user.find(kind=ui.linear_progress).elements)


async def test_a_running_transcription_shows_progress_until_it_is_aborted(
    hanging_env: Env,
) -> None:
    env = hanging_env
    user = env.user
    run_id = await start_recording(env)
    bars = _progress_bars(user)  # the level meters
    user.find(marker="stop").click()
    await settle()

    await until(lambda: _progress_bars(user) == bars + 1, deadline_s=10)
    await until(lambda: "Hanging (10 %)" in label_texts(user), deadline_s=10)

    user.find(marker=f"abort:{run_id}").click()
    await settle()
    await until(lambda: _progress_bars(user) == bars, deadline_s=10)
    assert "Hanging (10 %)" not in label_texts(user)


async def test_a_finished_job_shows_no_progress_and_a_cancelled_one_no_error(env: Env) -> None:
    user = env.user
    bars = _progress_bars(user)
    cancelled = JobStatus(state=JobState.CANCELLED, stage="Stale stage", error="Stale reason")
    info = add_run(env, 1, status=cancelled)

    await select_run(env, info.id)

    assert _progress_bars(user) == bars
    assert "Stale stage" not in label_texts(user)
    assert "Stale reason" not in label_texts(user)
    assert not has_marker(user, f"error:{info.id}")


async def test_a_failed_job_shows_its_error_and_nothing_else_of_the_job(env: Env) -> None:
    user = env.user
    bars = _progress_bars(user)
    failed = JobStatus(state=JobState.FAILED, stage="Stale stage", error="Out of memory")
    info = add_run(env, 1, status=failed)

    await select_run(env, info.id)

    assert "Out of memory" in label_texts(user)
    assert _progress_bars(user) == bars


async def test_transcribing_shows_the_queued_job_at_once(hanging_env: Env) -> None:
    env = hanging_env
    info = add_run(env, 1, audio=100)
    await select_run(env, info.id)

    env.user.find(marker=f"transcribe:{info.id}").click()
    await settle()

    assert has_marker(env.user, f"abort:{info.id}")
    env.user.find(marker=f"abort:{info.id}").click()
    await settle()
    await until(
        lambda: (s := env.jobs.watch.status(info.id)) is not None and s.state is JobState.CANCELLED
    )


async def test_a_job_cut_off_by_closing_the_window_says_so_and_can_be_started_again(
    env: Env,
) -> None:
    running = JobStatus(state=JobState.RUNNING, stage="Transcribing", progress=0.4)
    info = add_run(env, 1, audio=100, status=running)  # loaded as after a restart

    await select_run(env, info.id)

    assert "PyScribe was closed before this job finished. Start it again." in label_texts(env.user)
    assert element_of(env.user, f"status:{info.id}", ui.badge).text == "Failed"
    assert has_marker(env.user, f"transcribe:{info.id}")


def _transcribing_play(request: EngineRequest) -> list[EngineEvent]:
    """Report 42 % of the transcription, then run until aborted."""
    del request
    return [Progress("Transcribing", 0.42)]


@pytest.fixture
async def transcribing_env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, _transcribing_play):
        yield e


async def test_a_running_job_shows_its_percentage_in_the_list_and_under_the_title(
    transcribing_env: Env,
) -> None:
    env = transcribing_env
    run_id = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.user.find(marker="stop").click()
    await settle()
    await until(
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.RUNNING
    )

    await until(lambda: _badge_text(env, run_id) == "Transcribing 42 %", deadline_s=5)
    await env.user.should_see("Transcribing (42 %)")
    env.user.find(marker=f"abort:{run_id}").click()
    await settle()


def _badge_text(env: Env, run_id: str) -> str:
    badge = env.user.find(marker=f"status:{run_id}").elements.pop()
    assert isinstance(badge, ui.badge)
    return str(badge.text)
