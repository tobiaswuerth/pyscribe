"""Write what a PyScribe release stores, as the fixtures its successor's upgrade tests read.

Run it with the release installed instead of this checkout (without its dependencies, which
these files need none of but pydantic and platformdirs); it writes a folder named by the
release's version:

    uv venv --python 3.12 .nox/fixtures
    uv pip install --python .nox/fixtures --no-deps pyscribe-app==2.3.0
    uv pip install --python .nox/fixtures pydantic platformdirs
    .nox/fixtures/Scripts/python tests/upgrades/write_fixtures.py  # bin/python elsewhere

It uses the models, fields and file names every 2.x release has, so it runs against any of them,
and the settings later releases added where the release has them; what it writes is how that
release serializes them. Everything in it is made up.
"""

import sys
from datetime import UTC, datetime
from pathlib import Path

import pyscribe
from pyscribe.domain.jobs import JobState, JobStatus, TranscriptCounts
from pyscribe.domain.notes import RunNotes, Summary
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript, Utterance, format_transcript
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.jobs.protocol import Manifest
from pyscribe.storage.settings import Settings, TranscriptionSettings

RUN_ID = "2026-11-26_09-30-00"
CREATED = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
WORKER_ACCESS = "fixture-token"
"""A made-up worker token."""
ADDED_SETTINGS: dict[str, object] = {
    "notes_dirs": (Path("/srv/vault"), Path("/srv/vault-2")),
    "summary_tool": "pi",
    "summary_tool_models": {"pi": "anthropic/sonnet"},
    "summary_command": "my-summarizer --fast",
}
"""Settings of 2.3 on, written by a release that has them."""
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
    """Return the files of one transcribed, summarized and archived recording, by name."""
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
    notes = RunNotes(title="Kick-off", summary=summary, archived=True)
    transcript = _transcript()
    return {
        "recording.json": info.model_dump_json(indent=2),
        "transcription.json": status.model_dump_json(indent=2),
        "transcript.json": transcript.model_dump_json(indent=2),
        "transcript.txt": format_transcript(transcript),
        "notes.json": notes.model_dump_json(indent=2),
    }


def _settings() -> str:
    transcription = TranscriptionSettings(
        backend="remote",
        options=OPTIONS,
        remote_url="http://gpu-box.example:41738",
        remote_token=WORKER_ACCESS,
        auto_transcribe=False,
    )
    settings = Settings(
        save_dir=Path("/srv/recordings"),
        selected_devices=("input:Example Headset",),
        transcription=transcription,
        summary_model="sonnet",
        notes_dir=Path("/srv/vault"),
    )
    added = {name: value for name, value in ADDED_SETTINGS.items() if name in Settings.model_fields}
    return settings.model_copy(update=added).model_dump_json(indent=2)


def main(fixtures: Path) -> Path:
    """Write the release's files into `fixtures`/<its version>, and return that folder."""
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
