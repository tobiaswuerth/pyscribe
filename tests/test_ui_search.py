"""Searching the recordings from the page: every word they hold, best hits first, with context."""

import asyncio
import threading
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import override

import pytest
from fakes import WAIT_S
from nicegui import ui
from ui_bulk_checks import SUMMARY
from ui_harness import (
    Env,
    add_run,
    echo_play,
    has_marker,
    is_listed,
    page_env,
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
    await settle()


async def _reload(env: Env) -> None:
    env.user.find(marker="refresh-runs").click()
    await settle()


async def test_a_word_of_a_transcript_finds_its_recording_and_shows_where(env: Env) -> None:
    spoken = add_run(env, 1, transcript=_spoken("Frau Müller bringt das Budget mit."))
    other = add_run(env, 2, transcript=_spoken("Nichts davon."))
    await _reload(env)

    await _search(env, "muller")
    await until(lambda: not is_listed(env.user, other.id), deadline_s=5)

    assert is_listed(env.user, spoken.id)
    await env.user.should_see(marker=f"snippet:{spoken.id}")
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
    await until(lambda: not is_listed(env.user, other.id), deadline_s=5)

    assert is_listed(env.user, spoken.id)


async def test_a_summary_word_finds_the_recording(env: Env) -> None:
    summarized = add_run(env, 1, notes=RunNotes(title="Weekly", summary=SUMMARY))
    other = add_run(env, 2, notes=RunNotes(title="Other"))
    await _reload(env)

    await _search(env, SUMMARY.markdown.split()[-1])
    await until(lambda: not is_listed(env.user, other.id), deadline_s=5)

    assert is_listed(env.user, summarized.id)


async def test_a_title_hit_is_listed_before_a_transcript_hit(env: Env) -> None:
    in_transcript = add_run(env, 2, transcript=_spoken("Wir reden über das Budget."))
    in_title = add_run(env, 1, notes=RunNotes(title="Budget"))
    add_run(env, 3, notes=RunNotes(title="Other"))
    await _reload(env)

    await _search(env, "budget")
    await until(lambda: len(_listed_order(env)) == 2, deadline_s=5)

    assert _listed_order(env) == [in_title.id, in_transcript.id]
    assert not has_marker(env.user, f"snippet:{in_title.id}")


async def test_clearing_the_search_lists_every_recording_newest_first(env: Env) -> None:
    first, second = add_run(env, 1), add_run(env, 2)
    await _reload(env)
    await _search(env, "zzz")
    await env.user.should_see("No recording matches.")

    env.user.find(marker="search").clear()
    await settle()

    await until(lambda: _listed_order(env) == [second.id, first.id], deadline_s=5)


class _HeldSearch(RunSearch):
    """Answers the query "older" only once `release` is set, and every query at once else."""

    def __init__(self, store: RunStore) -> None:
        super().__init__(store)
        self.release = threading.Event()
        self.asked: list[str] = []

    @override
    def find(self, query: str, views: Sequence[RunView]) -> list[Hit]:
        self.asked.append(query)
        if query == "older":
            assert self.release.wait(WAIT_S)
        return [Hit(query, 0, 0, None)]


async def test_a_search_answered_late_leaves_the_newer_ones_hits(env: Env) -> None:
    held = _HeldSearch(env.store)
    env.controller.search = held
    listing, state = env.page.listing, env.page.w.state

    older = asyncio.create_task(listing.search("older"))
    await until(lambda: held.asked == ["older"])
    await listing.search("newer")
    held.release.set()
    await older

    assert state.hits == [Hit("newer", 0, 0, None)]
