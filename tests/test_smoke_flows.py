import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import override

import httpx2
import pytest
from fakes import FakeHub
from samples import MIC
from smoke_flows import check_entry_life, step_app, step_flows, step_recorded, step_several
from smoke_harness import (
    Change,
    Controllers,
    Room,
    Transcribing,
    Unfaithful,
    hub,
    outside_for,
    run,
    smoke_in,
    summarizing,
    unfaithful_store,
)
from smoke_support import CPU, Outside, Smoke

from pyscribe.domain.notes import RunNotes
from pyscribe.domain.search import Hit
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.storage.settings import Settings
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.search import RunSearch
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.views import RunView


@pytest.mark.parametrize("step", [step_flows, step_several, step_recorded])
def test_the_flows_of_the_app_pass(tmp_path: Path, step: Callable[[Smoke], None]) -> None:
    run(tmp_path, step, outside_for(tmp_path))


def without_token(tmp_path: Path) -> Outside:
    return replace(outside_for(tmp_path), hub=hub(tmp_path, FakeHub(token=None)))


@pytest.mark.parametrize(
    ("step", "failure"),
    [
        (step_flows, "the import was not queued"),
        (step_several, "transcribing several left some out"),
        (step_recorded, "the recording was not queued"),
    ],
)
def test_a_transcription_that_is_not_queued_fails_the_flow(
    tmp_path: Path, step: Callable[[Smoke], None], failure: str
) -> None:
    with pytest.raises(AssertionError, match=failure):
        run(tmp_path, step, without_token(tmp_path))


def test_a_file_transcribed_to_no_words_fails_the_flow(tmp_path: Path) -> None:
    outside = replace(outside_for(tmp_path), local_runner=Transcribing(text=""))

    with pytest.raises(AssertionError, match="transcribed to no words"):
        run(tmp_path, step_flows, outside)


def forget_title(notes: RunNotes) -> RunNotes:
    return notes.model_copy(update={"title": None})


def never_archived(notes: RunNotes) -> RunNotes:
    return notes.model_copy(update={"archived": False})


@pytest.mark.parametrize(
    ("unfaithful", "failure"),
    [
        (Unfaithful(notes_read=forget_title), "summarizing lost the title"),
        (Unfaithful(notes_read=never_archived), "archiving set to True did not stick"),
        (Unfaithful(audio_size=1), "deleting the audio must free it"),
        (Unfaithful(keeps_deleted=True), "the deleted entry is still listed"),
    ],
    ids=["title", "archive", "audio", "delete"],
)
def test_a_folder_that_keeps_the_wrong_thing_fails_the_flow(
    tmp_path: Path, unfaithful: Unfaithful, failure: str
) -> None:
    outside = replace(outside_for(tmp_path), store=unfaithful_store(unfaithful))

    with pytest.raises(AssertionError, match=failure):
        run(tmp_path, step_flows, outside)


@pytest.mark.parametrize(
    ("lost", "failure"),
    [
        ({"title": None}, "the saved note .* lacks the title or the summary"),
        ({"summary": None}, "the saved note .* lacks the title or the summary"),
    ],
    ids=["title", "summary"],
)
def test_a_note_saved_without_what_was_shown_fails_the_flow(
    tmp_path: Path, lost: dict[str, None], failure: str
) -> None:
    vault = tmp_path / "smoke" / "vault"

    def read(notes: RunNotes) -> RunNotes:
        # The folder is made once the note shown was checked, before it is saved.
        return notes.model_copy(update=lost) if vault.exists() else notes

    outside = replace(outside_for(tmp_path), store=unfaithful_store(Unfaithful(notes_read=read)))

    with pytest.raises(AssertionError, match=failure):
        run(tmp_path, step_flows, outside)


class _FindsNothing(RunSearch):
    @override
    def find(self, query: str, views: Sequence[RunView]) -> list[Hit]:
        del query, views
        return []


def finding_nothing(services: Services, settings: Settings) -> tuple[Services, Settings]:
    return replace(services, search=_FindsNothing), settings


def pi_with_a_model(services: Services, settings: Settings) -> tuple[Services, Settings]:
    return services, settings.model_copy(update={"summary_tool_models": {"pi": "large"}})


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        (summarizing(Notes("Plan", "## Summary")), "the exported note lacks the title or"),
        (finding_nothing, "searching 'meting 1' did not find the entry"),
        (pi_with_a_model, "not written by the tool chosen"),
    ],
    ids=["summary", "search", "tool"],
)
def test_an_app_that_answers_wrongly_fails_the_flow(
    tmp_path: Path, change: Change, failure: str
) -> None:
    with pytest.raises(AssertionError, match=failure):
        run(tmp_path, step_flows, outside_for(tmp_path, Controllers(change)))


def test_a_folder_saved_in_last_that_is_not_offered_first_fails_the_flow(tmp_path: Path) -> None:
    vault = tmp_path / "smoke" / "vault"

    def prefer_the_vault(controller: AppController) -> None:
        def choose_again() -> None:
            if (vault / "Project B").exists() and controller.notes.folder != vault.resolve():
                controller.notes.set_folder(vault)

        controller.guard.when_changed(choose_again)

    with pytest.raises(AssertionError, match="is not offered first"):
        run(tmp_path, step_flows, outside_for(tmp_path, Controllers(then=prefer_the_vault)))


def test_an_entry_the_list_shows_without_counts_fails_the_flow(tmp_path: Path) -> None:
    said = Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo")
    with smoke_in(tmp_path, outside_for(tmp_path)) as smoke:
        smoke.store.save_transcript(
            smoke.run_id, Transcript(utterances=(said,), model="parakeet-cpu", language="de")
        )

        with pytest.raises(AssertionError, match="would show no words or speakers"):
            check_entry_life(smoke, smoke.controller(CPU), smoke.run_id)


def test_an_action_on_several_that_leaves_one_out_fails(tmp_path: Path) -> None:
    def archived(notes: RunNotes) -> RunNotes:
        return notes.model_copy(update={"archived": True})

    outside = replace(
        outside_for(tmp_path), store=unfaithful_store(Unfaithful(notes_read=archived))
    )

    with pytest.raises(AssertionError, match="an action on several left some out"):
        run(tmp_path, step_several, outside)


def test_a_microphone_that_delivers_nothing_fails_the_recording_flow(tmp_path: Path) -> None:
    outside = outside_for(tmp_path, room=Room(silent=frozenset({MIC.id})))

    with pytest.raises(AssertionError, match="or a microphone's is empty"):
        run(tmp_path, step_recorded, outside)


@dataclass
class _App:
    returncode: int | None = None
    error: str = ""
    terminated: bool = False

    def communicate(self, *, timeout: float) -> tuple[str, str]:
        del timeout
        return "", self.error

    def terminate(self) -> None:
        self.terminated = True


PAGE = "<p>Microphones</p><p>Recordings</p>"
REFUSED = _App(returncode=1, error="PyScribe is already running")


@dataclass
class _Server:
    second: _App = field(default_factory=lambda: replace(REFUSED))
    status: int = 200
    text: str = PAGE
    error: httpx2.HTTPError | None = None
    first: _App = field(default_factory=_App)
    started: list[list[str]] = field(default_factory=list[list[str]])
    asked: list[str] = field(default_factory=list[str])

    def launch(self, argv: list[str]) -> _App:
        self.started.append(argv)
        return self.first if len(self.started) == 1 else self.second

    def get(self, url: str) -> httpx2.Response:
        self.asked.append(url)
        if self.error is not None:
            raise self.error
        return httpx2.Response(self.status, text=self.text)


def serve(tmp_path: Path, server: _Server) -> None:
    outside = replace(
        outside_for(tmp_path), launch=server.launch, get=server.get, port=lambda: 4321
    )
    run(tmp_path, step_app, outside)


def test_an_app_that_serves_its_page_and_refuses_a_second_passes(tmp_path: Path) -> None:
    server = _Server()

    serve(tmp_path, server)

    settings = json.loads((tmp_path / "smoke" / "settings.json").read_text(encoding="utf-8"))
    assert settings["save_dir"] == str(tmp_path / "smoke" / "app-runs")
    assert server.asked[0] == "http://127.0.0.1:4321/"
    assert server.started[0] == server.started[1]
    assert server.started[0][:4] == ["--mode", "server", "--port", "4321"]
    assert server.first.terminated
    assert server.second.terminated


@pytest.mark.parametrize(
    "server",
    [
        _Server(status=500),
        _Server(text="<p>Microphones</p>"),
        _Server(text="<p>Recordings</p>"),
        _Server(error=httpx2.ConnectError("refused")),
    ],
    ids=["error status", "no recordings", "no microphones", "no connection"],
)
def test_a_page_that_is_not_built_fails_and_ends_the_app(tmp_path: Path, server: _Server) -> None:
    with pytest.raises(AssertionError, match="timed out waiting for the app page"):
        serve(tmp_path, server)

    assert server.first.terminated


@pytest.mark.parametrize(
    "second",
    [_App(returncode=0, error="already running"), _App(returncode=1, error="no settings")],
    ids=["started", "another error"],
)
def test_a_second_app_that_is_not_refused_fails(tmp_path: Path, second: _App) -> None:
    server = _Server(second=second)

    with pytest.raises(RuntimeError, match="a second app on the same settings was not refused"):
        serve(tmp_path, server)

    assert server.first.terminated
    assert second.terminated
