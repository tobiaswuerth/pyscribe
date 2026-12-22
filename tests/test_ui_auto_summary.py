import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fake_core import Script
from fakes import at_line
from hang_guards import joined, threads_end, wait_released, wait_until
from nicegui import ui
from samples import MIC
from ui_bulk_checks import press, select_all, transcribed
from ui_checks import list_dots, open_settings, recorded_again
from ui_harness import (
    Env,
    Play,
    add_run,
    echo_play,
    element_of,
    elements_marked,
    hides,
    page_env,
    sees,
    settle,
    start_recording,
    transcribed_recording,
    until,
)

from pyscribe.domain.jobs import JobState
from pyscribe.engine.api import EngineRequest, Failed
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.stages import SUMMARIZE


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


def _failing_first() -> Play:
    plays = 0

    def play(request: EngineRequest) -> Script:
        nonlocal plays
        plays += 1
        return [Failed("Grafikkarte überhitzt")] if plays == 1 else echo_play(request)

    return play


@pytest.fixture
async def failing_first(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, _failing_first()):
        yield e


def _loading(env: Env, run_id: str) -> bool:
    buttons = elements_marked(env.user, lambda m: m == f"summarize:{run_id}")
    return any(b.props.get("loading") for b in buttons if isinstance(b, ui.button))


async def _transcribe_again(env: Env, run_id: str) -> None:
    await sees(env.user, marker=f"transcript-menu:{run_id}")
    env.user.find(marker=f"transcript-menu:{run_id}").click()
    await settle(env)
    options = env.controller.settings.transcription.options
    model = f"transcribe-with:{run_id}:{options.language}:{options.model}"
    assert elements_marked(env.user, lambda m: m == model)
    env.user.find(marker=model).click()


def _summarized(env: Env, run_id: str) -> bool:
    return env.store.load_notes(run_id).summary is not None


async def test_the_setting_is_off_until_switched_on_and_kept(env: Env) -> None:
    await open_settings(env)
    assert element_of(env.user, "auto-summarize", ui.switch).value is False

    env.user.find(marker="auto-summarize").click()
    await settle(env)

    assert env.controller.automatic.summaries
    assert env.settings_store.load().auto_summarize


async def test_a_finished_transcription_is_summarized_without_a_click(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()

    run_id = await transcribed_recording(env)

    await until(env, env.summarizer.started.is_set)
    await until(env, lambda: _loading(env, run_id))
    env.summarizer.hold.set()
    await until(env, lambda: _summarized(env, run_id))
    await sees(env.user, marker=f"summary:{run_id}")
    await sees(env.user, "Plan für Q1")
    await until(env, lambda: not _loading(env, run_id))
    await sees(env.user, marker=f"summary-menu:{run_id}")


async def test_the_list_shows_the_automatic_summary_being_written(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    run_id = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)

    await until(env, lambda: list_dots(env, run_id)[SUMMARIZE] == "running")
    env.summarizer.hold.set()
    await until(env, lambda: list_dots(env, run_id)[SUMMARIZE] == "done")


async def test_summarizing_several_goes_past_one_the_automatic_summary_is_writing(
    env: Env,
) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    automatic = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    other = transcribed(env, 3)
    await select_all(env, [automatic, other])

    await press(env, "bulk-summarize")
    env.summarizer.hold.set()

    await until(env, lambda: _summarized(env, other))
    await until(env, lambda: _summarized(env, automatic))
    assert not env.user.notify.contains("already being summarized")


async def test_summarizing_several_counts_only_the_summaries_it_wrote(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    automatic = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    other = transcribed(env, 3)
    await select_all(env, [automatic, other])

    await press(env, "bulk-summarize")
    env.summarizer.hold.set()

    await until(env, lambda: env.user.notify.contains("Summarized 1 recording."))
    assert not env.user.notify.contains("Summarized 2")


async def test_summarizing_only_what_is_being_summarized_says_there_is_nothing_to_do(
    env: Env,
) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    automatic = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    await select_all(env, [automatic, add_run(env, 3).id])

    await press(env, "bulk-summarize")
    await until(env, lambda: env.user.notify.contains("Nothing to do: the summary is"))
    env.summarizer.hold.set()

    await until(env, lambda: _summarized(env, automatic))
    assert not env.user.notify.contains("Summarized 0")


async def test_the_recording_stops_showing_its_summary_being_written_once_it_is_written(
    env: Env,
) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    run_id = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    saved, looked = threading.Event(), threading.Event()

    def window_looks_before_the_automation_moves_on() -> None:
        if not saved.is_set() and _summarized(env, run_id):
            saved.set()
            wait_released(looked, "the window never looked")

    env.controller.guard.when_changed(window_looks_before_the_automation_moves_on)
    env.summarizer.hold.set()
    await until(env, saved.is_set)
    await sees(env.user, marker=f"summary:{run_id}")
    assert not _loading(env, run_id)
    await sees(env.user, marker=f"summary-menu:{run_id}")

    looked.set()

    await until(env, lambda: not _loading(env, run_id))
    await sees(env.user, marker=f"summary-menu:{run_id}")


async def test_with_the_setting_off_a_transcription_is_not_summarized(env: Env) -> None:
    off = await transcribed_recording(env)
    env.controller.automatic.set_summaries(enabled=True)

    on = await recorded_again(env)

    await until(env, lambda: _summarized(env, on))
    assert len(env.summarizer.calls) == 1
    assert not _summarized(env, off)


async def test_a_failed_transcription_is_not_summarized(failing_first: Env) -> None:
    env = failing_first
    env.controller.automatic.set_summaries(enabled=True)
    failed = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.user.find(marker="stop").click()
    await until(
        failing_first,
        lambda: (s := env.jobs.watch.status(failed)) is not None and s.state is JobState.FAILED,
    )

    done = await recorded_again(env)

    await until(failing_first, lambda: _summarized(env, done))
    assert len(env.summarizer.calls) == 1
    assert not _summarized(env, failed)


async def test_a_failed_automatic_summary_is_shown_on_its_recording(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.error = "Not logged in · Please run /login"

    run_id = await transcribed_recording(env)

    await sees(env.user, "The automatic summary failed: Not logged in · Please run /login")
    await sees(env.user, marker=f"text:{run_id}")
    assert not _summarized(env, run_id)
    env.summarizer.error = None
    env.user.find(marker=f"summarize:{run_id}").click()
    await until(env, lambda: _summarized(env, run_id))
    await hides(env.user, "The automatic summary failed")


async def test_transcribing_again_writes_the_summary_anew(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    run_id = await transcribed_recording(env)
    await until(env, lambda: _summarized(env, run_id))
    env.summarizer.notes = Notes("Plan für Q2", "## Summary\n\nNeu geschrieben.")

    await _transcribe_again(env, run_id)

    await until(
        env,
        lambda: (
            (summary := env.store.load_notes(run_id).summary) is not None
            and "Neu geschrieben." in summary.markdown
        ),
    )
    await sees(env.user, "Neu geschrieben.")
    assert len(env.summarizer.calls) == 2


async def test_a_summary_replaced_automatically_is_shown_being_written(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    run_id = await transcribed_recording(env)
    await until(env, lambda: _summarized(env, run_id))
    env.summarizer.hold = threading.Event()

    await _transcribe_again(env, run_id)

    await until(env, lambda: _loading(env, run_id))
    await until(env, lambda: list_dots(env, run_id)[SUMMARIZE] == "running")
    await sees(env.user, marker=f"summary:{run_id}")
    env.summarizer.hold.set()
    await until(env, lambda: list_dots(env, run_id)[SUMMARIZE] == "done")
    await sees(env.user, marker=f"summary-menu:{run_id}")


async def test_a_summary_pressed_by_hand_meanwhile_is_the_one_kept(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    first_written = env.summarizer.hold = threading.Event()
    first = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    by_hand = await recorded_again(env)  # its automatic summary waits behind the first one's
    hand_written = env.summarizer.hold = threading.Event()
    await sees(env.user, marker=f"summarize:{by_hand}")

    env.user.find(marker=f"summarize:{by_hand}").click()
    await until(env, lambda: len(env.summarizer.calls) == 2)
    first_written.set()
    await until(
        env, lambda: _summarized(env, first) and env.controller.automatic.summarizing is None
    )
    hand_written.set()

    await until(env, lambda: _summarized(env, by_hand))
    assert len(env.summarizer.calls) == 2
    assert env.controller.automatic.problem(by_hand, None) is None


async def test_a_new_summary_that_fails_is_shown_beside_the_old_one(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    run_id = await transcribed_recording(env)
    await until(env, lambda: _summarized(env, run_id))
    env.summarizer.error = "Not logged in · Please run /login"

    await _transcribe_again(env, run_id)

    await sees(env.user, "The automatic summary failed: Not logged in · Please run /login")
    await sees(env.user, marker=f"summary:{run_id}")


async def test_summaries_still_waiting_are_not_started_once_the_app_stops(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    first = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    waiting = await recorded_again(env)

    with threads_end():
        stopping = threading.Thread(target=env.controller.automatic.stop)
        stopping.start()
        wait_until(
            lambda: at_line(stopping, "Worker.stop", "self._thread.join"),
            what="the end of the app to wait for the summary",
        )
        env.summarizer.hold.set()
        joined(stopping)

    assert [run for run in (first, waiting) if _summarized(env, run)] == [first]
    assert len(env.summarizer.calls) == 1


async def test_an_automatic_summary_that_fails_unexpectedly_is_shown_and_the_next_is_written(
    env: Env,
) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    first = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    waiting = await recorded_again(env)
    env.summarizer.crashes.append(KeyError("summary"))

    env.summarizer.hold.set()

    await until(env, lambda: _summarized(env, waiting))
    assert not _summarized(env, first)
    assert env.controller.automatic.problem(first, None) == "KeyError: 'summary'"


async def test_turning_them_off_leaves_the_waiting_ones_unwritten(env: Env) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    first = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    waiting = await recorded_again(env)

    await open_settings(env)
    env.user.find(marker="auto-summarize").click()
    await settle(env)
    env.summarizer.hold.set()

    await until(env, lambda: _summarized(env, first))
    await until(env, lambda: env.controller.automatic.summarizing is None)
    assert not _summarized(env, waiting)
    assert len(env.summarizer.calls) == 1


async def test_a_recording_transcribed_again_while_its_summary_waits_is_summarized_once(
    env: Env,
) -> None:
    env.controller.automatic.set_summaries(enabled=True)
    env.summarizer.hold = threading.Event()
    first = await transcribed_recording(env)
    await until(env, env.summarizer.started.is_set)
    waiting = await recorded_again(env)
    transcribed: list[str] = []
    env.jobs.when_transcribed(transcribed.append)

    await _transcribe_again(env, waiting)
    await until(env, lambda: transcribed == [waiting])
    env.summarizer.hold.set()

    await until(env, lambda: _summarized(env, first) and _summarized(env, waiting))
    await until(env, lambda: env.controller.automatic.summarizing is None)
    assert len(env.summarizer.calls) == 2
