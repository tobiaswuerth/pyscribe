# It runs against the release it writes for, from 3.3.0 on: the models and fields every release
# since 2.0 has, and the fields later releases added where the release has them. What it writes is
# how that release serializes them. Everything in it is made up.

import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

import pyscribe
from pyscribe.domain.file_names import RECOGNITION_FILE, WAVE_FILE
from pyscribe.domain.jobs import JobState, JobStatus, TranscriptCounts
from pyscribe.domain.notes import RunNotes, Summary
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import (
    AudioStamp,
    Recognition,
    Transcript,
    Utterance,
    Word,
    format_transcript,
)
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.domain.wave import StoredWave
from pyscribe.jobs.protocol import Manifest
from pyscribe.storage.settings import Settings, TranscriptionSettings

RUN_ID = "2026-11-26_09-30-00"
CREATED = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
WORKER_ACCESS = "fixture-token"
ADDED_SETTINGS: dict[str, object] = {
    "notes_dirs": (Path("/srv/vault"), Path("/srv/vault-2")),
    "summary_tool": "pi",
    "summary_tool_models": {"pi": "anthropic/sonnet"},
    "summary_command": "my-summarizer --fast",
    "auto_summarize": True,
    "delete_audio_after": "30d",
    "layout": {"recordings": {"width": 320, "open": False}, "recorder": {"width": 240}},
    "window": {"width": 1500, "height": 1000, "maximized": True},
    "check_updates": False,
    "skipped_version": "3.9.0",
}
ADDED_TRANSCRIPTION_SETTINGS: dict[str, object] = {
    "apple_gpu": False,
    "apple_gpu_off_because": "The Apple GPU failed on a test recording.",
}
ADDED_NOTES: dict[str, object] = {
    "exports": (
        {"folder": "/srv/vault", "file": "20261126 - Kick-off.md", "at": CREATED},
        {
            "folder": "/srv/texts",
            "format": "text",
            "file": "20261126 - Kick-off.txt",
            "at": CREATED,
        },
    ),
}
OPTIONS = TranscriptionOptions(
    model="german-turbo", device=ComputeDevice.CPU, language="de", diarize=True
)


def _transcript() -> Transcript:
    return Transcript(
        utterances=(
            Utterance(start=0.0, end=2.0, speaker="Speaker 1", text="Grüezi mitenand."),
            Utterance(start=2.5, end=4.0, speaker="Speaker 2", text="Hello, everyone."),
        ),
        model="german-turbo",
        language="de",
    )


def _run_files() -> dict[str, str]:
    track = TrackInfo(
        file="01-mic-example-headset.flac",
        label="Mic",
        kind=TrackKind.INPUT,
        device_name="Example Headset",
        sample_rate=48000,
    )
    info = RunInfo(
        id=RUN_ID, created=CREATED, duration_s=62.5, state=RecordingState.COMPLETE, tracks=(track,)
    )
    status = JobStatus(
        state=JobState.DONE,
        progress=1.0,
        model="german-turbo",
        backend="local",
        started_at=CREATED,
        finished_at=CREATED,
        counts=TranscriptCounts(words=5, speakers=2),
    )
    summary = Summary(markdown="## Summary\n\nA greeting.", model="haiku", created=CREATED)
    added = _known(ADDED_NOTES, RunNotes)
    notes = RunNotes.model_validate(
        {"title": "Kick-off", "summary": summary, "archived": True} | added
    )
    transcript = _transcript()
    stamp = AudioStamp(file=track.file, size=12, modified_ns=int(CREATED.timestamp()) * 10**9)
    kept = Recognition(
        model=OPTIONS.model,
        language=OPTIONS.language,
        audio=(stamp,),
        words=(Word(start=0.0, end=0.8, text="Grüezi"),),
    )
    wave = StoredWave(audio=(stamp,), per_second=100, loudest=0.5, peaks=b"AID/")
    return {
        "recording.json": info.model_dump_json(indent=2),
        "transcription.json": status.model_dump_json(indent=2),
        "transcript.json": transcript.model_dump_json(indent=2),
        "transcript.txt": format_transcript(transcript),
        "notes.json": notes.model_dump_json(indent=2),
        RECOGNITION_FILE: kept.model_dump_json(),
        WAVE_FILE: wave.model_dump_json(),
    }


def _settings() -> str:
    transcription = TranscriptionSettings(
        backend="remote",
        options=OPTIONS,
        remote_url="http://gpu-box.example:41738",
        remote_token=WORKER_ACCESS,
        auto_transcribe=False,
    )
    transcription = TranscriptionSettings.model_validate(
        transcription.model_dump() | _known(ADDED_TRANSCRIPTION_SETTINGS, TranscriptionSettings)
    )
    settings = Settings(
        save_dir=Path("/srv/recordings"),
        selected_devices=("input:Example Headset",),
        transcription=transcription,
        summary_model="sonnet",
        notes_dir=Path("/srv/vault"),
    )
    added = _known(ADDED_SETTINGS, Settings)
    return Settings.model_validate(settings.model_dump() | added).model_dump_json(indent=2)


def _known(added: dict[str, object], model: type[BaseModel]) -> dict[str, object]:
    return {name: value for name, value in added.items() if name in model.model_fields}


def main(fixtures: Path) -> Path:
    target = fixtures / pyscribe.__version__
    files = {f"runs/{RUN_ID}/{name}": text for name, text in _run_files().items()}
    files["settings.json"] = _settings()
    files["manifest.json"] = Manifest(options=OPTIONS, tracks=("01-mic.flac",)).model_dump_json()
    for name, text in files.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return target


if __name__ == "__main__":
    written = main(Path(__file__).parent)
    sys.stdout.write(f"Wrote what PyScribe {pyscribe.__version__} stores to {written}.\n")
