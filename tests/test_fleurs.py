import io
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from fleurs import Clip, clips, normalise

ROWS = "1\ta.wav\tErster Satz.\n2\tb.wav\tZweiter Satz.\n"


@dataclass
class _Hub:
    interrupted: bool = False
    asked: list[str] = field(default_factory=list[str])

    def __call__(self, repo_id: str, filename: str, *, repo_type: str, local_dir: Path) -> str:
        assert (repo_id, repo_type) == ("google/fleurs", "dataset")
        self.asked.append(filename)
        target = local_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith(".tsv"):
            target.write_text(ROWS, encoding="utf-8")
        else:
            _archive(target)
            if self.interrupted:
                target.write_bytes(target.read_bytes()[:20])
        return str(target)


def _archive(target: Path) -> None:
    with tarfile.open(target, "w:gz") as archive:
        folder = tarfile.TarInfo("dev/folder.wav")
        folder.type = tarfile.DIRTYPE
        archive.addfile(folder)
        for name in ("dev/a.wav", "../../b.wav", "dev/notes.txt"):
            member = tarfile.TarInfo(name)
            member.size = 3
            archive.addfile(member, io.BytesIO(b"abc"))


def test_the_clips_of_a_language_are_downloaded_once(tmp_path: Path) -> None:
    hub = _Hub()

    first = clips("de", folder=tmp_path / "fleurs", download=hub)
    again = clips("de", folder=tmp_path / "fleurs", download=hub)

    audio = tmp_path / "fleurs" / "audio" / "de_de"
    assert first == [Clip(audio / "a.wav", "Erster Satz."), Clip(audio / "b.wav", "Zweiter Satz.")]
    assert again == first
    assert hub.asked == ["data/de_de/dev.tsv", "data/de_de/audio/dev.tar.gz"]


def test_a_split_without_its_texts_is_downloaded_again(tmp_path: Path) -> None:
    folder = tmp_path / "fleurs"
    first = clips("de", folder=folder, download=_Hub())
    (folder / "data" / "de_de" / "dev.tsv").unlink()
    (folder / "audio" / "de_de" / "a.wav").write_bytes(b"old")

    assert clips("de", folder=folder, download=_Hub()) == first
    assert first[0].path.read_bytes() == b"abc"


def test_only_the_wav_files_are_extracted_into_the_folder_itself(tmp_path: Path) -> None:
    clips("en", folder=tmp_path / "fleurs", download=_Hub())

    audio = tmp_path / "fleurs" / "audio" / "en_us"
    assert sorted(path.name for path in audio.iterdir()) == ["a.wav", "b.wav"]
    assert (audio / "b.wav").read_bytes() == b"abc"
    assert not (tmp_path / "b.wav").exists()


@pytest.mark.parametrize(("limit", "count"), [(0, 0), (1, 1), (5, 2), (None, 2)])
def test_as_many_clips_as_asked_for_are_given(
    tmp_path: Path, limit: int | None, count: int
) -> None:
    assert len(clips("de", limit, folder=tmp_path, download=_Hub())) == count


def test_an_interrupted_download_is_not_taken_for_the_split(tmp_path: Path) -> None:
    with pytest.raises((tarfile.TarError, EOFError)):
        clips("de", folder=tmp_path, download=_Hub(interrupted=True))

    assert not (tmp_path / "audio" / "de_de").exists()
    assert len(clips("de", folder=tmp_path, download=_Hub())) == 2
    assert (tmp_path / "audio" / "de_de" / "a.wav").exists()


@pytest.mark.parametrize(
    ("text", "normal"),
    [
        ("Die Straße bleibt lang.", "die strasse bleibt lang"),
        ("  Ja,  nein —\nvielleicht!  ", "ja nein vielleicht"),
        ("U\u0308ber", "über"),
        ("", ""),
    ],
)
def test_texts_are_compared_without_case_punctuation_or_sharp_s(text: str, normal: str) -> None:
    assert normalise(text) == normal
