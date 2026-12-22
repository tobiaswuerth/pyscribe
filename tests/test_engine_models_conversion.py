import errno
import os
from pathlib import Path

import pytest
from fakes import held_briefly

from pyscribe.domain.transcription import preset
from pyscribe.engine import models
from pyscribe.engine.models import ensure_converted, models_dir, whisper_model_path

NOW_S = 1_800_000_000.0
OTHER_PID, THIRD_PID = os.getpid() + 1, os.getpid() + 2


def _now() -> float:
    return NOW_S


def test_converted_models_live_in_the_user_cache() -> None:
    german = preset("german-turbo")

    path = Path(whisper_model_path(german))

    assert path == models_dir() / "ct2" / "primeline--whisper-large-v3-turbo-german"
    assert models_dir().name == "models"
    assert models_dir().parent.name == "PyScribe"


def test_conversion_is_staged_and_cached(tmp_path: Path) -> None:
    german = preset("german-turbo")
    calls: list[str] = []

    def convert(repo: str, out: Path) -> None:
        calls.append(repo)
        (out / "model.bin").write_bytes(b"x")

    first = ensure_converted(german, convert, root=tmp_path, now=_now)
    second = ensure_converted(german, convert, root=tmp_path, now=_now)

    assert first == second == whisper_model_path(german, root=tmp_path)
    assert calls == [german.source]
    assert sorted(p.name for p in (tmp_path / "ct2").iterdir()) == [
        "primeline--whisper-large-v3-turbo-german"
    ]


def test_failed_conversion_leaves_nothing_behind(tmp_path: Path) -> None:
    def convert(repo: str, out: Path) -> None:
        del repo
        (out / "partial.bin").write_bytes(b"x")
        msg = "download interrupted"
        raise ConnectionError(msg)

    with pytest.raises(ConnectionError):
        ensure_converted(preset("german-turbo"), convert, root=tmp_path, now=_now)

    assert list((tmp_path / "ct2").iterdir()) == []


def _partial(root: Path, pid: int, age_s: float) -> Path:
    target = Path(whisper_model_path(preset("german-turbo"), root=root))
    folder = target.with_name(f"{target.name}.partial-{pid}")
    folder.mkdir(parents=True)
    (folder / "model.bin.tmp").write_bytes(b"several gigabytes, in reality")
    then = NOW_S - age_s
    for path in (folder / "model.bin.tmp", folder):
        os.utime(path, (then, then))
    return folder


def _convert(repo: str, out: Path) -> None:
    del repo
    (out / "model.bin").write_bytes(b"x")


def test_conversion_left_behind_by_an_aborted_job_is_cleaned_up(tmp_path: Path) -> None:
    german = preset("german-turbo")
    target = Path(whisper_model_path(german, root=tmp_path))
    _partial(tmp_path, OTHER_PID, age_s=models.STALE_PARTIAL_S + 60)

    ensure_converted(german, _convert, root=tmp_path, now=_now)

    assert sorted(p.name for p in target.parent.iterdir()) == [target.name]


def test_a_conversion_another_engine_is_still_writing_is_left_alone(tmp_path: Path) -> None:
    german = preset("german-turbo")
    other = _partial(tmp_path, OTHER_PID, age_s=60)  # the worker and the app share this folder

    ensure_converted(german, _convert, root=tmp_path, now=_now)

    assert (other / "model.bin.tmp").exists()


def test_a_staging_folder_left_by_an_earlier_process_with_the_same_id_is_replaced(
    tmp_path: Path,
) -> None:
    german = preset("german-turbo")
    own = _partial(tmp_path, os.getpid(), age_s=60)  # a killed engine whose process id was reused

    path = ensure_converted(german, _convert, root=tmp_path, now=_now)

    assert (Path(path) / "model.bin").read_bytes() == b"x"
    assert not own.exists()


def test_a_model_that_a_concurrent_engine_finished_first_is_used(tmp_path: Path) -> None:
    german = preset("german-turbo")
    target = Path(whisper_model_path(german, root=tmp_path))

    def convert_while_another_engine_finishes(repo: str, out: Path) -> None:
        target.mkdir(parents=True)  # the other engine renames its staging folder into place
        (target / "model.bin").write_bytes(b"from the other engine")
        _convert(repo, out)

    path = ensure_converted(german, convert_while_another_engine_finishes, root=tmp_path, now=_now)

    assert path == str(target)
    assert (target / "model.bin").read_bytes() == b"from the other engine"
    assert sorted(p.name for p in target.parent.iterdir()) == [target.name]


def test_a_conversion_that_could_not_be_moved_into_place_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[Path] = []
    waits: list[float] = []

    def refuse(self: Path, target: Path) -> Path:
        del target
        attempts.append(self)
        msg = "access denied"
        raise PermissionError(msg)

    monkeypatch.setattr(Path, "replace", refuse)

    with pytest.raises(PermissionError, match="access denied"):
        ensure_converted(
            preset("german-turbo"), _convert, root=tmp_path, now=_now, sleep=waits.append
        )

    assert len(attempts) == models.MOVE_ATTEMPTS
    assert waits == [models.MOVE_DELAY_S] * (models.MOVE_ATTEMPTS - 1)


def test_a_conversion_another_program_holds_briefly_is_moved_once_it_is_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusals = held_briefly(monkeypatch, 3)
    waits: list[float] = []

    path = ensure_converted(
        preset("german-turbo"), _convert, root=tmp_path, now=_now, sleep=waits.append
    )

    assert (Path(path) / "model.bin").exists()
    assert refusals == []
    assert waits == [models.MOVE_DELAY_S] * 3
    assert sorted(p.name for p in Path(path).parent.iterdir()) == [Path(path).name]


def test_a_model_another_engine_finished_while_ours_was_held_is_used_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    german = preset("german-turbo")
    target = Path(whisper_model_path(german, root=tmp_path))
    waits: list[float] = []

    def held_while_the_other_engine_finishes(self: Path, destination: Path) -> Path:
        # Windows refuses to rename a folder onto one that holds files, as it refuses a held one.
        del self
        if not destination.exists():
            destination.mkdir(parents=True)
            (destination / "model.bin").write_bytes(b"from the other engine")
        msg = "Access is denied"
        raise PermissionError(msg)

    monkeypatch.setattr(Path, "replace", held_while_the_other_engine_finishes)

    path = ensure_converted(german, _convert, root=tmp_path, now=_now, sleep=waits.append)

    assert path == str(target)
    assert (target / "model.bin").read_bytes() == b"from the other engine"
    assert waits == [models.MOVE_DELAY_S]


def test_a_model_another_engine_moved_into_place_at_the_same_moment_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    german = preset("german-turbo")
    target = Path(whisper_model_path(german, root=tmp_path))
    waits: list[float] = []

    def taken_by_the_other_engine(self: Path, destination: Path) -> Path:
        del self
        destination.mkdir(parents=True)
        (destination / "model.bin").write_bytes(b"from the other engine")
        msg = "Directory not empty"
        raise OSError(errno.ENOTEMPTY, msg)

    monkeypatch.setattr(Path, "replace", taken_by_the_other_engine)

    path = ensure_converted(german, _convert, root=tmp_path, now=_now, sleep=waits.append)

    assert path == str(target)
    assert (target / "model.bin").read_bytes() == b"from the other engine"
    assert waits == []


def test_a_model_folder_left_without_its_model_is_replaced(tmp_path: Path) -> None:
    german = preset("german-turbo")
    target = Path(whisper_model_path(german, root=tmp_path))
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}", encoding="utf-8")
    waits: list[float] = []

    path = ensure_converted(german, _convert, root=tmp_path, now=_now, sleep=waits.append)

    assert (Path(path) / "model.bin").read_bytes() == b"x"
    assert not (Path(path) / "config.json").exists()
    assert sorted(p.name for p in target.parent.iterdir()) == [target.name]
    assert waits == []


def test_ready_ctranslate2_repos_are_used_directly(tmp_path: Path) -> None:
    def convert(repo: str, out: Path) -> None:
        raise AssertionError((repo, out))

    stock = preset("multilingual-large-v3")
    assert ensure_converted(stock, convert, root=tmp_path, now=_now) == stock.source


def test_a_staging_folder_that_cannot_be_inspected_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    german = preset("german-turbo")
    other = _partial(tmp_path, OTHER_PID, age_s=models.STALE_PARTIAL_S + 60)
    real_stat = Path.stat

    def stat(self: Path, **options: bool) -> os.stat_result:
        if self.name == "model.bin.tmp":  # its engine deletes the file right now
            raise FileNotFoundError(self)
        return real_stat(self, **options)

    monkeypatch.setattr(Path, "stat", stat)

    ensure_converted(german, _convert, root=tmp_path, now=_now)

    monkeypatch.undo()
    assert other.exists()


@pytest.mark.parametrize(
    ("folder_age_s", "file_age_s"),
    [(60, models.STALE_PARTIAL_S + 60), (models.STALE_PARTIAL_S + 60, 60)],
    ids=["a fresh folder with an old file", "an old folder with a fresh file"],
)
def test_a_staging_folder_counts_as_old_by_its_newest_file_or_folder(
    tmp_path: Path, folder_age_s: float, file_age_s: float
) -> None:
    other = _partial(tmp_path, OTHER_PID, age_s=60)
    for path, age in ((other / "model.bin.tmp", file_age_s), (other, folder_age_s)):
        then = NOW_S - age
        os.utime(path, (then, then))

    ensure_converted(preset("german-turbo"), _convert, root=tmp_path, now=_now)

    assert other.exists()


@pytest.mark.parametrize(("age_h", "kept"), [(5.9, True), (6.1, False)])
def test_a_staging_folder_is_stale_after_six_hours(
    tmp_path: Path, age_h: float, *, kept: bool
) -> None:
    other = _partial(tmp_path, OTHER_PID, age_s=age_h * 3600)

    ensure_converted(preset("german-turbo"), _convert, root=tmp_path, now=_now)

    assert other.exists() is kept


def test_a_stale_staging_folder_that_cannot_be_deleted_does_not_stop_the_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    german = preset("german-turbo")
    other = _partial(tmp_path, OTHER_PID, age_s=models.STALE_PARTIAL_S + 60)
    real_unlink = os.unlink

    def unlink(path: str, *, dir_fd: int | None = None) -> None:
        if Path(path).name == "model.bin.tmp":  # a virus scanner holds it
            msg = "in use by another process"
            raise PermissionError(msg)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)

    path = ensure_converted(german, _convert, root=tmp_path, now=_now)

    monkeypatch.undo()
    assert (Path(path) / "model.bin").exists()
    assert other.exists()


def test_a_staging_folder_left_by_an_aborted_conversion_goes_once_the_model_exists(
    tmp_path: Path,
) -> None:
    german = preset("german-turbo")
    ensure_converted(german, _convert, root=tmp_path, now=_now)
    stale = _partial(tmp_path, OTHER_PID, age_s=models.STALE_PARTIAL_S + 60)
    fresh = _partial(tmp_path, THIRD_PID, age_s=60)

    ensure_converted(german, _convert, root=tmp_path, now=_now)

    assert not stale.exists()
    assert fresh.exists()
