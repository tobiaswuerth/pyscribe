from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from samples import NOW
from ui_checks import old_runs
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    hides,
    is_listed,
    label_texts,
    labels_in,
    long_transcript,
    page_env,
    reload_folder,
    sees,
    select_run,
    settle,
    start_recording,
    until,
)

from pyscribe.domain.notes import RunNotes, format_created
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.view.describe import short_date


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_search_narrows_the_list(env: Env) -> None:
    user = env.user
    first, second = old_runs(env, 2)
    env.store.save_notes(second, RunNotes(title="Budget review"))
    reload_folder(user)
    await settle(env)

    user.find(marker="search").type("budget")
    await until(env, lambda: is_listed(user, first) is False)

    await sees(user, marker=f"run:{second}")


async def test_a_search_without_a_hit_says_so(env: Env) -> None:
    old_runs(env, 1)
    reload_folder(env.user)
    await settle(env)

    env.user.find(marker="search").type("zzz")

    await sees(env.user, "No recording matches.")


NO_MATCH = "No recording matches."


async def test_on_open_the_newest_recording_is_selected_and_highlighted(env: Env) -> None:
    user = env.user
    oldest, middle, newest = old_runs(env, 3)

    await user.open("/")

    await sees(user, marker=f"title:{newest}")
    assert not has_marker(user, f"title:{middle}")
    assert not has_marker(user, f"title:{oldest}")
    await hides(user, "Ready to record")
    assert "selected" in element_of(user, f"run:{newest}", ui.element).classes
    assert "selected" not in element_of(user, f"run:{middle}", ui.element).classes
    assert "selected" not in element_of(user, f"run:{oldest}", ui.element).classes


async def test_the_highlight_follows_the_selection(env: Env) -> None:
    user = env.user
    older, newer = old_runs(env, 2)
    await user.open("/")

    user.find(marker=f"run:{older}").click()
    await settle(env)

    assert "selected" in element_of(user, f"run:{older}", ui.element).classes
    assert "selected" not in element_of(user, f"run:{newer}", ui.element).classes
    assert has_marker(user, f"title:{older}")
    assert not has_marker(user, f"title:{newer}")


async def test_the_no_match_message_comes_and_goes_with_the_search(env: Env) -> None:
    user = env.user
    old_runs(env, 1)
    reload_folder(user)
    await settle(env)
    assert NO_MATCH not in label_texts(user)

    user.find(marker="search").type("zzz")
    await until(env, lambda: NO_MATCH in label_texts(user))

    user.find(marker="search").clear()
    await until(env, lambda: NO_MATCH not in label_texts(user))


async def test_a_search_matches_the_date_and_the_id_not_only_the_title(env: Env) -> None:
    user = env.user
    first = add_run(env, 1, notes=RunNotes(title="Alpha"))
    second = add_run(env, 2, notes=RunNotes(title="Beta"))
    reload_folder(user)
    await settle(env)

    user.find(marker="search").type(format_created(second.created))
    await until(env, lambda: not is_listed(user, first.id))
    assert is_listed(user, second.id)

    user.find(marker="search").clear()
    user.find(marker="search").type(first.id)
    await until(env, lambda: not is_listed(user, second.id))
    assert is_listed(user, first.id)


async def test_subtitles_show_duration_and_speakers_but_not_the_date_the_title_is(env: Env) -> None:
    user = env.user
    recorded = add_run(
        env, 1, transcript=long_transcript(), status=done_status(), names=("Mic A", "B")
    )
    imported = add_run(env, 2, source="import", names=("a.flac", "b.flac"), audio_deleted=True)

    await select_run(env, recorded.id)
    title = short_date(recorded.created, year=NOW.year)
    assert labels_in(user, f"run:{recorded.id}") == [title, "1:02:05", "\u00b7", "2", ""]

    await select_run(env, imported.id)
    title = short_date(imported.created, year=NOW.year)
    assert labels_in(user, f"run:{imported.id}") == [title, "1:02:05", ""]
    assert format_duration(imported.duration_s) == "1:02:05"


async def test_the_subtitles_of_a_running_recording_have_no_duration(env: Env) -> None:
    user = env.user
    run_id = await start_recording(env)
    env.clock.advance(5.0)

    await until(env, lambda: labels_in(user, f"run:{run_id}")[1:2] == ["Microphone"])
    assert labels_in(user, f"run:{run_id}") == [
        short_date(NOW, year=NOW.year),
        "Microphone",
        "0:05",
    ]
    user.find(marker="stop").click()
    await settle(env)


async def test_searching_keeps_the_search_field_and_its_focus(env: Env) -> None:
    old_runs(env, 2)
    reload_folder(env.user)
    await settle(env)
    field = element_of(env.user, "search", ui.input)

    env.user.find(marker="search").type("zzz")
    await until(env, lambda: NO_MATCH in label_texts(env.user))

    assert element_of(env.user, "search", ui.input) is field


async def test_an_untitled_recording_does_not_show_its_date_twice(env: Env) -> None:
    old_runs(env, 1)
    reload_folder(env.user)
    await settle(env)

    date = short_date(NOW.replace(day=1), year=NOW.year)
    labels = label_texts(env.user)
    assert labels.count(date) == 1
    assert "1:00" in labels
    assert f"{date} · 1:00" not in labels
