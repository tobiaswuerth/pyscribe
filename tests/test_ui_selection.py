"""The list of recordings on the page: selecting, searching, and what each entry reads."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_checks import old_runs
from ui_harness import (
    NOW,
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    is_listed,
    label_texts,
    long_transcript,
    page_env,
    select_run,
    settle,
    start_recording,
    until,
)

from pyscribe.domain.notes import RunNotes
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.formatting import format_created


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_search_narrows_the_list(env: Env) -> None:
    user = env.user
    first, second = old_runs(env, 2)
    env.store.save_notes(second, RunNotes(title="Budget review"))
    user.find(marker="refresh-runs").click()
    await settle()

    user.find(marker="search").type("budget")
    await until(lambda: is_listed(user, first) is False, deadline_s=5)

    await user.should_see(marker=f"run:{second}")


async def test_a_search_without_a_hit_says_so(env: Env) -> None:
    old_runs(env, 1)
    env.user.find(marker="refresh-runs").click()
    await settle()

    env.user.find(marker="search").type("zzz")

    await env.user.should_see("No recording matches.")


NO_MATCH = "No recording matches."


async def test_on_open_the_newest_recording_is_selected_and_highlighted(env: Env) -> None:
    user = env.user
    oldest, middle, newest = old_runs(env, 3)

    await user.open("/")

    await user.should_see(marker=f"title:{newest}")
    assert not has_marker(user, f"title:{middle}")
    assert not has_marker(user, f"title:{oldest}")
    await user.should_not_see("Ready to record")
    assert "selected" in element_of(user, f"run:{newest}", ui.element).classes
    assert "selected" not in element_of(user, f"run:{middle}", ui.element).classes
    assert "selected" not in element_of(user, f"run:{oldest}", ui.element).classes


async def test_the_highlight_follows_the_selection(env: Env) -> None:
    user = env.user
    older, newer = old_runs(env, 2)
    await user.open("/")

    user.find(marker=f"run:{older}").click()
    await settle()

    assert "selected" in element_of(user, f"run:{older}", ui.element).classes
    assert "selected" not in element_of(user, f"run:{newer}", ui.element).classes
    assert has_marker(user, f"title:{older}")
    assert not has_marker(user, f"title:{newer}")


async def test_the_no_match_message_comes_and_goes_with_the_search(env: Env) -> None:
    user = env.user
    old_runs(env, 1)
    user.find(marker="refresh-runs").click()
    await settle()
    assert NO_MATCH not in label_texts(user)

    user.find(marker="search").type("zzz")
    await until(lambda: NO_MATCH in label_texts(user), deadline_s=5)

    user.find(marker="search").clear()
    await until(lambda: NO_MATCH not in label_texts(user), deadline_s=5)


async def test_a_search_matches_the_date_and_the_id_not_only_the_title(env: Env) -> None:
    user = env.user
    first = add_run(env, 1, notes=RunNotes(title="Alpha"))
    second = add_run(env, 2, notes=RunNotes(title="Beta"))
    user.find(marker="refresh-runs").click()
    await settle()

    user.find(marker="search").type(format_created(second.created))
    await until(lambda: not is_listed(user, first.id), deadline_s=5)
    assert is_listed(user, second.id)

    user.find(marker="search").clear()
    user.find(marker="search").type(first.id)
    await until(lambda: not is_listed(user, second.id), deadline_s=5)
    assert is_listed(user, first.id)


async def test_subtitles_show_date_duration_and_source(env: Env) -> None:
    user = env.user
    recorded = add_run(
        env, 1, transcript=long_transcript(), status=done_status(), names=("Mic A", "B")
    )
    imported = add_run(env, 2, source="import", names=("a.flac", "b.flac"), audio_deleted=True)

    await select_run(env, recorded.id)
    created = format_created(recorded.created)
    assert "1:02:05" in label_texts(user)  # the list entry: its date is its title already
    assert f"{created} · 1:02:05 · Mic, Mic · german-turbo" in label_texts(user)  # the heading

    await select_run(env, imported.id)
    created = format_created(imported.created)
    assert f"{created} · 1:02:05 · imported from a.flac, b.flac · audio deleted" in label_texts(
        user
    )
    assert format_duration(imported.duration_s) == "1:02:05"


async def test_the_subtitles_of_a_running_recording_have_no_duration(env: Env) -> None:
    user = env.user
    await start_recording(env)
    env.clock.advance(5.0)

    created = format_created(NOW)
    await until(lambda: f"{created} · Mic" in label_texts(user), deadline_s=5)
    assert [label for label in label_texts(user) if " · " in label] == [f"{created} · Mic"]
    user.find(marker="stop").click()
    await settle()


async def test_searching_keeps_the_search_field_and_its_focus(env: Env) -> None:
    old_runs(env, 2)
    env.user.find(marker="refresh-runs").click()
    await settle()
    field = element_of(env.user, "search", ui.input)

    env.user.find(marker="search").type("zzz")
    await until(lambda: NO_MATCH in label_texts(env.user), deadline_s=5)

    assert element_of(env.user, "search", ui.input) is field


async def test_an_untitled_recording_does_not_show_its_date_twice(env: Env) -> None:
    old_runs(env, 1)
    env.user.find(marker="refresh-runs").click()
    await settle()

    date = format_created(NOW.replace(day=1))
    labels = label_texts(env.user)
    assert labels.count(date) == 1  # the title; the subtitle only adds the length
    assert "1:00" in labels
    assert f"{date} · 1:00" not in labels
