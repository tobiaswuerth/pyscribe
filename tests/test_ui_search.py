import asyncio
import threading
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import override

import pytest
from hang_guards import wait_released
from nicegui import ui
from ui_bulk_checks import SUMMARY
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    has_marker,
    is_listed,
    page_env,
    reload_folder,
    sees,
    settle,
    until,
)

from pyscribe.domain.notes import RunNotes
from pyscribe.domain.search import Hit
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.storage.runs import RunStore
from pyscribe.ui.control.search import RunSearch
from pyscribe.ui.control.views import RunView


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


def _spoken(text: str) -> Transcript:
    utterances = (Utterance(start=0, end=4, speaker="Speaker 1", text=text),)
    return Transcript(utterances=utterances, model="german-turbo", language="de")


def _listed_order(env: Env) -> list[str]:
    return list(env.page.run_list.items)


async def _search(env: Env, query: str) -> None:
    env.user.find(marker="search").clear()
    env.user.find(marker="search").type(query)
    await settle(env)


async def _reload(env: Env) -> None:
    reload_folder(env.user)
    await settle(env)


async def test_a_word_of_a_transcript_finds_its_recording_and_shows_where(env: Env) -> None:
    spoken = add_run(env, 1, transcript=_spoken("Frau Müller bringt das Budget mit."))
    other = add_run(env, 2, transcript=_spoken("Nichts davon."))
    await _reload(env)

    await _search(env, "muller")
    await until(env, lambda: not is_listed(env.user, other.id))

    assert is_listed(env.user, spoken.id)
    await sees(env.user, marker=f"snippet:{spoken.id}")
    marked = [
        str(label.text)
        for label in env.user.find(marker=f"snippet-mark:{spoken.id}").elements
        if isinstance(label, ui.label)
    ]
    assert marked == ["Müller"]


async def test_a_typo_still_finds_the_recording(env: Env) -> None:
    spoken = add_run(env, 1, transcript=_spoken("Wir besprechen die Quartalsplanung."))
    other = add_run(env, 2, transcript=_spoken("Etwas anderes."))
    await _reload(env)

    await _search(env, "quartalsplanunk")
    await until(env, lambda: not is_listed(env.user, other.id))

    assert is_listed(env.user, spoken.id)


async def test_a_summary_word_finds_the_recording(env: Env) -> None:
    summarized = add_run(env, 1, notes=RunNotes(title="Weekly", summary=SUMMARY))
    other = add_run(env, 2, notes=RunNotes(title="Other"))
    await _reload(env)

    await _search(env, SUMMARY.markdown.split()[-1])
    await until(env, lambda: not is_listed(env.user, other.id))

    assert is_listed(env.user, summarized.id)


async def test_a_title_hit_is_listed_before_a_transcript_hit(env: Env) -> None:
    in_transcript = add_run(env, 2, transcript=_spoken("Wir reden über das Budget."))
    in_title = add_run(env, 1, notes=RunNotes(title="Budget"))
    add_run(env, 3, notes=RunNotes(title="Other"))
    await _reload(env)

    await _search(env, "budget")
    await until(env, lambda: len(_listed_order(env)) == 2)

    assert _listed_order(env) == [in_title.id, in_transcript.id]
    assert not has_marker(env.user, f"snippet:{in_title.id}")


async def test_clearing_the_search_lists_every_recording_newest_first(env: Env) -> None:
    first, second = add_run(env, 1), add_run(env, 2)
    await _reload(env)
    await _search(env, "zzz")
    await sees(env.user, "No recording matches.")

    env.user.find(marker="search").clear()
    await settle(env)

    await until(env, lambda: _listed_order(env) == [second.id, first.id])


async def test_a_search_that_finds_only_archived_recordings_says_so(env: Env) -> None:
    add_run(env, 1, notes=RunNotes(title="Budget", archived=True))
    add_run(env, 2)
    await _reload(env)

    await _search(env, "Budget")

    await sees(env.user, "Only archived recordings match.")


async def test_coming_back_to_the_window_keeps_the_list_and_the_search_as_they_are(
    env: Env,
) -> None:
    kept = add_run(env, 1, notes=RunNotes(title="Budget plan"))
    archived = add_run(env, 2, notes=RunNotes(title="Budget old", archived=True))
    await _reload(env)
    await _search(env, "Budget")
    await until(env, lambda: env.page.w.state.hits is not None)
    env.user.find(marker="show-archived").click()
    await settle(env)
    item = env.page.run_list.items[kept.id]

    await _reload(env)

    assert env.page.run_list.items[kept.id] is item
    assert element_of(env.user, "search", ui.input).value == "Budget"
    assert has_marker(env.user, f"run:{archived.id}")


class _HeldSearch(RunSearch):
    def __init__(self, store: RunStore) -> None:
        super().__init__(store)
        self.release = threading.Event()
        self.asked: list[str] = []

    @override
    def find(self, query: str, views: Sequence[RunView]) -> list[Hit]:
        self.asked.append(query)
        if query == "older":
            wait_released(self.release, "the test never let the search finish")
        return [Hit(query, 0, 0, None)]


async def test_a_search_answered_late_leaves_the_newer_ones_hits(tmp_path: Path) -> None:
    searches: list[_HeldSearch] = []

    def held_search(store: RunStore) -> RunSearch:
        searches.append(_HeldSearch(store))
        return searches[-1]

    async for env in page_env(tmp_path, echo_play, search=held_search):
        listing, state = env.page.listing, env.page.w.state

        older = asyncio.create_task(listing.search("older"))
        await until(env, lambda: [search.asked for search in searches] == [["older"]])
        await listing.search("newer")
        searches[0].release.set()
        await older

        assert state.hits == [Hit("newer", 0, 0, None)]
