"""FLEURS dev clips (public, CC-BY-4.0) for the benchmark and smoke test, German or English.

Downloaded once per language into .bench/fleurs (git-ignored; delete the folder to re-download).
"""

import csv
import re
import shutil
import tarfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1] / ".bench"
FLEURS = ROOT / "fleurs"
CONFIGS = {"de": "de_de", "en": "en_us"}


@dataclass(frozen=True)
class Clip:
    path: Path
    text: str
    sentence_id: str


def clips(language: str = "de", limit: int | None = None) -> list[Clip]:
    config = CONFIGS[language]
    tsv = FLEURS / "data" / config / "dev.tsv"
    audio = FLEURS / "audio" / config
    if not tsv.exists() or not audio.is_dir():
        _download(config)
    with tsv.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    found = [Clip(audio / r[1], r[2], r[0]) for r in rows]
    return found[:limit] if limit is not None else found


def _download(config: str) -> None:
    print(f"Downloading the FLEURS {config} dev split (about 250 MB) into", FLEURS)
    hf_hub_download(
        "google/fleurs", f"data/{config}/dev.tsv", repo_type="dataset", local_dir=FLEURS
    )
    archive_path = hf_hub_download(
        "google/fleurs", f"data/{config}/audio/dev.tar.gz", repo_type="dataset", local_dir=FLEURS
    )
    # Extracted next to the final folder and renamed when complete: an interrupted download must
    # not leave a partial folder that later runs take for the whole split.
    audio = FLEURS / "audio" / f"{config}.partial"
    shutil.rmtree(audio, ignore_errors=True)
    audio.mkdir(parents=True)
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
    audio.replace(FLEURS / "audio" / config)


def normalise(text: str) -> str:
    """Lowercase, no punctuation, ß written as ss (Swiss spelling counts as correct)."""
    text = unicodedata.normalize("NFC", text).lower().replace("ß", "ss")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
