import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fake_core import Script
from nicegui import ui
from nicegui.testing.user import User
from samples import MIC
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    elements_marked,
    hang_play,
    has_marker,
    label_texts,
    labels_in,
    page_env,
    sees,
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
    await sees(user, "Recording")
    run_id = env.controller.recording.status().run_id
    assert run_id is not None
    user.find(marker="stop").click()
    await settle(hanging_env)
    await sees(user, "Recorded")

    user.find(marker=f"transcribe:{run_id}").click()
    await settle(hanging_env)
    await until(
        hanging_env,
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.stage == "Hanging",
    )
    await sees(user, marker=f"abort:{run_id}")
    user.find(marker=f"abort:{run_id}").click()
    await settle(hanging_env)

    await until(
        hanging_env,
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.CANCELLED,
    )
    await sees(user, marker=f"transcribe:{run_id}")
    assert not has_marker(user, f"abort:{run_id}")
    assert not has_marker(user, f"progress:{run_id}")


async def test_entry_can_be_transcribed_again_with_another_model(env: Env) -> None:
    run_id = await transcribed_recording(env)

    env.user.find(marker=f"transcribe-with:{run_id}:de:multilingual-large-v3").click()
    await settle(env)

    await until(
        env,
        lambda: (
            (s := env.jobs.watch.status(run_id)) is not None
            and (s.state, s.model) == (JobState.DONE, "multilingual-large-v3")
        ),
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
    await settle(failing_env)

    await until(
        failing_env,
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.FAILED,
    )
    await sees(env.user, marker=f"error:{run_id}")
    await sees(env.user, "Grafikkarte überhitzt")
    await sees(env.user, "Transcription failed.")
    assert "Transcribe" in labels_in(env.user, "step:transcribe")
    assert "failed" in element_of(env.user, f"card:{run_id}", ui.element).classes


async def test_progress_stays_put_when_the_job_list_is_empty_for_a_moment(
    hanging_env: Env,
) -> None:
    env = hanging_env
    run_id = await start_recording(env)
    env.user.find(marker="stop").click()
    await settle(hanging_env)
    await until(
        hanging_env,
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.stage == "Hanging",
    )
    await sees(env.user, marker=f"progress:{run_id}")
    assert "10%" in labels_in(env.user, "step:transcribe")

    env.jobs.switches.empty_reads = 1
    await env.page.tick()

    await sees(env.user, marker=f"progress:{run_id}")
    assert "10%" in labels_in(env.user, "step:transcribe")
    await settle(hanging_env)
    env.user.find(marker=f"abort:{run_id}").click()
    await settle(hanging_env)


async def _one_queued_behind_another(env: Env) -> str:
    running, queued = (add_run(env, day, audio=10).id for day in (1, 2))
    env.controller.actions.transcribe(running)
    env.controller.actions.transcribe(queued)
    await select_run(env, queued)
    return queued


async def test_a_queued_transcription_still_says_so_after_the_window_ticks(
    hanging_env: Env,
) -> None:
    await _one_queued_behind_another(hanging_env)

    await hanging_env.page.tick()

    assert labels_in(hanging_env.user, "step:transcribe") == ["Transcribe", "Queued"]


async def test_the_progress_shown_between_redraws_names_its_step_and_stage(
    hanging_env: Env,
) -> None:
    env = hanging_env
    queued = await _one_queued_behind_another(env)
    waiting = env.jobs.watch.status(queued)
    assert waiting is not None
    started = waiting.model_copy(
        update={"state": JobState.RUNNING, "progress": 0.1, "stage": "Separating speakers"}
    )

    env.page.detail.run.update_progress({queued: started})

    assert labels_in(env.user, "step:transcribe") == ["Transcribing", "10%"]
    root = element_of(env.user, "step:transcribe", ui.element)
    tips = [e.text for e in root.descendants() if isinstance(e, ui.tooltip)]
    assert tips == ["Separating speakers \u00b7 10%"]


def _progress_bars(user: User) -> int:
    return len(elements_marked(user, lambda marker: marker.startswith("progress:")))


async def test_a_running_transcription_shows_progress_until_it_is_aborted(
    hanging_env: Env,
) -> None:
    env = hanging_env
    user = env.user
    run_id = await start_recording(env)
    bars = _progress_bars(user)
    user.find(marker="stop").click()
    await settle(hanging_env)

    await until(hanging_env, lambda: _progress_bars(user) == bars + 1)
    await until(hanging_env, lambda: "10%" in labels_in(user, "step:transcribe"))
    assert "Transcribing" in labels_in(user, "step:transcribe")

    user.find(marker=f"abort:{run_id}").click()
    await settle(hanging_env)
    await until(hanging_env, lambda: _progress_bars(user) == bars)
    assert "10%" not in label_texts(user)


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
    await settle(hanging_env)

    assert has_marker(env.user, f"abort:{info.id}")
    env.user.find(marker=f"abort:{info.id}").click()
    await settle(hanging_env)
    await until(
        hanging_env,
        lambda: (s := env.jobs.watch.status(info.id)) is not None and s.state is JobState.CANCELLED,
    )


async def test_a_job_cut_off_by_closing_the_window_says_so_and_can_be_started_again(
    env: Env,
) -> None:
    running = JobStatus(state=JobState.RUNNING, stage="Transcribing", progress=0.4)
    info = add_run(env, 1, audio=100, status=running)

    await select_run(env, info.id)

    assert "PyScribe was closed before this job finished. Start it again." in label_texts(env.user)
    assert "Transcription failed." in label_texts(env.user)
    assert "Transcribe" in labels_in(env.user, "step:transcribe")
    assert has_marker(env.user, f"transcribe:{info.id}")


def _transcribing_play(request: EngineRequest) -> list[EngineEvent]:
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
    await settle(transcribing_env)
    await until(
        transcribing_env,
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.RUNNING,
    )

    await until(transcribing_env, lambda: _figure(env, run_id) == "42%")
    await until(transcribing_env, lambda: "42%" in labels_in(env.user, "step:transcribe"))
    env.user.find(marker=f"abort:{run_id}").click()
    await settle(transcribing_env)


@pytest.fixture
def step() -> threading.Event:
    return threading.Event()


@pytest.fixture
async def stepping_env(tmp_path: Path, step: threading.Event) -> AsyncIterator[Env]:
    def play(request: EngineRequest) -> Script:
        del request
        return [Progress("Loading speech model", 0.0), step, Progress("Finding speakers", 0.9, 0.3)]

    async for e in page_env(tmp_path, play):
        yield e


async def test_the_list_follows_a_running_job_from_stage_to_stage(
    stepping_env: Env, step: threading.Event
) -> None:
    env = stepping_env
    run_id = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.user.find(marker="stop").click()
    await settle(stepping_env)
    await until(stepping_env, lambda: _figure(env, run_id) == "0%")

    step.set()

    await until(stepping_env, lambda: _figure(env, run_id) == "90%")
    await until(
        stepping_env,
        lambda: any(t.startswith("90%") for t in labels_in(env.user, "step:transcribe")),
    )
    assert "Transcribing" in labels_in(env.user, "step:transcribe")
    env.user.find(marker=f"abort:{run_id}").click()
    await settle(stepping_env)


def _figure(env: Env, run_id: str) -> str:
    figure = element_of(env.user, f"status:{run_id}", ui.label)
    return str(figure.text)
