"""Saved files and the worker API are read by other PyScribe versions; formats only grow."""

import json

import pytest
from pydantic import BaseModel

from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.jobs.protocol import Manifest
from pyscribe.storage.settings import Settings

NEWER = {"added_in_a_later_version": True}
TRACK = {
    "file": "01-mic.flac",
    "label": "Mic",
    "kind": "input",
    "device_name": "Headset",
    "sample_rate": 48000,
}


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (
            RunInfo,
            {
                "id": "2026-11-26_09-30-00",
                "created": "2026-11-26T09:30:00Z",
                "duration_s": 1.0,
                "state": "complete",
                "tracks": [TRACK | NEWER],
            },
        ),
        (JobStatus, {"state": "done"}),
        (
            Transcript,
            {
                "utterances": [
                    {"start": 0, "end": 1, "speaker": "Speaker 1", "text": "Hallo"} | NEWER
                ],
                "model": "german-turbo",
                "language": "de",
            },
        ),
        (Settings, {"transcription": {"options": NEWER} | NEWER}),
        (Manifest, {"options": NEWER, "tracks": ["01-mic.flac"]}),
    ],
)
def test_fields_from_a_newer_version_are_ignored(
    model: type[BaseModel], data: dict[str, object]
) -> None:
    loaded = model.model_validate_json(json.dumps(data | NEWER))

    assert "added_in_a_later_version" not in loaded.model_dump_json()
