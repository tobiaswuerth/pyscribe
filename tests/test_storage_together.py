from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pyscribe.domain.cuts import Cut
from pyscribe.domain.file_names import INFO_FILE, TRANSCRIPT_JSON, TRANSCRIPT_TXT
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.storage.runs import RunStore

CREATED = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)


def _said(*texts: str) -> Transcript:
    lines = (
        Utterance(start=10 * n, end=10 * n + 5, speaker="Speaker 1", text=text)
        for n, text in enumerate(texts)
    )
    return Transcript(utterances=(*lines,), model="tiny", language="de")


def _run(store: RunStore) -> tuple[str, Path]:
    run_id, folder = store.folders.create(CREATED)
    complete = RecordingState.COMPLETE
    store.save_info(RunInfo(id=run_id, created=CREATED, duration_s=30.0, state=complete, tracks=()))
    return run_id, folder


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def _refuse_to_replace(monkeypatch: pytest.MonkeyPatch, held: Callable[[str], bool]) -> None:
    really = Path.replace

    def replace(self: Path, target: Path) -> Path:
        if held(target.name):
            msg = f"{target.name} is held"
            raise OSError(msg)
        return really(self, target)

    monkeypatch.setattr(Path, "replace", replace)


@pytest.mark.parametrize("held", [TRANSCRIPT_TXT, INFO_FILE])
def test_a_part_is_left_out_of_the_recording_and_of_its_text_or_of_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    store = RunStore(tmp_path)
    run_id, folder = _run(store)
    store.save_transcript(run_id, _said("Kept", "Left out"))
    before = _files(folder)

    with monkeypatch.context() as patched:
        _refuse_to_replace(patched, lambda name: name == held)
        with pytest.raises(OSError, match=f"{held} is held"):
            store.cuts.change(run_id, lambda _info: (Cut(start_s=9.0, end_s=16.0),))
    assert _files(folder) == before

    store.cuts.change(run_id, lambda _info: (Cut(start_s=9.0, end_s=16.0),))
    assert store.folders.read(run_id, TRANSCRIPT_TXT) == "[00:00:00] Speaker 1: Kept\n"


def test_a_crash_while_a_part_is_left_out_never_leaves_it_in_the_text_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path)
    run_id, _ = _run(store)
    store.save_transcript(run_id, _said("Kept", "Left out"))
    replaced: list[str] = []

    def recorded(name: str) -> bool:
        replaced.append(name)
        return False

    _refuse_to_replace(monkeypatch, recorded)

    store.cuts.change(run_id, lambda _info: (Cut(start_s=9.0, end_s=16.0),))

    assert replaced == [TRANSCRIPT_TXT, INFO_FILE]


@pytest.mark.parametrize("held", [TRANSCRIPT_TXT, TRANSCRIPT_JSON])
@pytest.mark.parametrize("earlier", [None, _said("Before")], ids=["first", "again"])
def test_a_transcript_is_stored_with_its_text_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str, earlier: Transcript | None
) -> None:
    store = RunStore(tmp_path)
    run_id, folder = _run(store)
    if earlier is not None:
        store.save_transcript(run_id, earlier)
    before = _files(folder)
    _refuse_to_replace(monkeypatch, lambda name: name == held)

    with pytest.raises(OSError, match=f"{held} is held"):
        store.save_transcript(run_id, _said("After"))

    assert _files(folder) == before


def test_a_text_that_cannot_be_put_back_is_logged_and_the_first_error_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = RunStore(tmp_path)
    run_id, folder = _run(store)
    store.save_transcript(run_id, _said("Before"))
    replaced: list[str] = []

    def from_the_second_on(name: str) -> bool:
        replaced.append(name)
        return len(replaced) > 1

    _refuse_to_replace(monkeypatch, from_the_second_on)

    with pytest.raises(OSError, match=f"{TRANSCRIPT_JSON} is held"):
        store.save_transcript(run_id, _said("After"))

    assert replaced == [TRANSCRIPT_TXT, TRANSCRIPT_JSON, TRANSCRIPT_TXT]
    assert [r.getMessage() for r in caplog.records] == [
        f"Could not put {folder / TRANSCRIPT_TXT} back as it was"
    ]
    assert [name for name in _files(folder) if name.endswith(".tmp")] == []
