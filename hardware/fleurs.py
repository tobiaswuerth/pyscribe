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
from typing import Protocol

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1] / ".bench"
FLEURS = ROOT / "fleurs"
CONFIGS = {"de": "de_de", "en": "en_us"}


@dataclass(frozen=True)
class Clip:
    path: Path
    text: str


class Download(Protocol):
    def __call__(self, repo_id: str, filename: str, *, repo_type: str, local_dir: Path) -> str: ...


def clips(
    language: str = "de",
    limit: int | None = None,
    *,
    folder: Path = FLEURS,
    download: Download = hf_hub_download,
) -> list[Clip]:
    config = CONFIGS[language]
    tsv = folder / "data" / config / "dev.tsv"
    audio = folder / "audio" / config
    if not tsv.exists() or not audio.is_dir():
        _download(config, folder, download)
    with tsv.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    found = [Clip(audio / r[1], r[2]) for r in rows]
    return found[:limit] if limit is not None else found


def _download(config: str, folder: Path, download: Download) -> None:
    print(f"Downloading the FLEURS {config} dev split (about 250 MB) into", folder)
    download("google/fleurs", f"data/{config}/dev.tsv", repo_type="dataset", local_dir=folder)
    archive_path = download(
        "google/fleurs", f"data/{config}/audio/dev.tar.gz", repo_type="dataset", local_dir=folder
    )
    # Extracted next to the final folder and renamed when complete: an interrupted download must
    # not leave a partial folder that later runs take for the whole split.
    audio = folder / "audio" / f"{config}.partial"
    shutil.rmtree(audio, ignore_errors=True)
    audio.mkdir(parents=True)
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            name = Path(member.name).name
            if not member.isfile() or not name.endswith(".wav"):
                continue
            archive.extract(member.replace(name=name), audio, filter="data")
    split = folder / "audio" / config
    shutil.rmtree(split, ignore_errors=True)
    audio.replace(split)


def normalise(text: str) -> str:
    """Swiss spelling counts as correct, so ß is written as ss."""
    text = unicodedata.normalize("NFC", text).lower().replace("ß", "ss")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
