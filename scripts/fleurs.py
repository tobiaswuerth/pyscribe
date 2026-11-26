"""German FLEURS dev clips (public, CC-BY-4.0) for the benchmark and smoke test.

Downloaded once into .bench/fleurs (git-ignored; delete the folder to re-download).
"""

import csv
import re
import tarfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1] / ".bench"
FLEURS = ROOT / "fleurs"


@dataclass(frozen=True)
class Clip:
    path: Path
    text: str
    sentence_id: str


def clips(limit: int | None = None) -> list[Clip]:
    tsv = FLEURS / "data" / "de_de" / "dev.tsv"
    audio = FLEURS / "audio"
    if not tsv.exists() or not audio.is_dir():
        _download()
    with tsv.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    found = [Clip(audio / r[1], r[2], r[0]) for r in rows]
    return found[:limit] if limit is not None else found


def _download() -> None:
    print("Downloading German FLEURS dev split (about 230 MB) into", FLEURS)
    hf_hub_download("google/fleurs", "data/de_de/dev.tsv", repo_type="dataset", local_dir=FLEURS)
    archive_path = hf_hub_download(
        "google/fleurs", "data/de_de/audio/dev.tar.gz", repo_type="dataset", local_dir=FLEURS
    )
    audio = FLEURS / "audio"
    audio.mkdir(exist_ok=True)
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if not member.isfile() or not name.endswith(".wav"):
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            with source:
                (audio / name).write_bytes(source.read())


def normalise(text: str) -> str:
    """Lowercase, no punctuation, ß written as ss (Swiss spelling counts as correct)."""
    text = unicodedata.normalize("NFC", text).lower().replace("ß", "ss")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
