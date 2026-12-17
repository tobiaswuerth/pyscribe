"""Saved files and the worker API are read by other PyScribe versions; formats only grow."""

import ast
import json
from pathlib import Path

import pytest
from pydantic import BaseModel

import pyscribe
from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.jobs.protocol import Health, Manifest
from pyscribe.storage.settings import Settings

NEWER = {"added_in_a_later_version": True}
FORMATS: list[tuple[type[BaseModel], dict[str, object]]] = [
    (
        RunInfo,
        {
            "id": "2026-11-26_09-30-00",
            "created": "2026-11-26T09:30:00Z",
            "duration_s": 1.0,
            "state": "complete",
            "tracks": [
                {
                    "file": "01-mic.flac",
                    "label": "Mic",
                    "kind": "input",
                    "device_name": "Headset",
                    "sample_rate": 48000,
                }
            ],
            "cuts": [{"start_s": 0.25, "end_s": 0.75}],
        },
    ),
    (JobStatus, {"state": "done", "counts": {"words": 3, "speakers": 1}}),
    (
        Transcript,
        {
            "utterances": [{"start": 0, "end": 1, "speaker": "Speaker 1", "text": "Hallo"}],
            "model": "german-turbo",
            "language": "de",
        },
    ),
    (
        RunNotes,
        {
            "title": "Plan",
            "summary": {"markdown": "M", "model": "haiku", "created": "2026-11-26T10:00:00Z"},
            "exports": [
                {
                    "folder": "Notes",
                    "format": "text",
                    "file": "20261126 - Plan.txt",
                    "at": "2026-11-26T10:05:00Z",
                }
            ],
        },
    ),
    (
        Settings,
        {
            "transcription": {"options": {}},
            "layout": {"recorder": {"width": 300, "open": False}},
            "window": {"width": 1500, "height": 1000},
        },
    ),
    (Manifest, {"options": {}, "tracks": ["01-mic.flac"]}),
    (Health, {}),
]


def _newer(data: object) -> object:
    if isinstance(data, dict):
        return {key: _newer(value) for key, value in data.items()} | NEWER
    if isinstance(data, list):
        return [_newer(item) for item in data]
    return data


def _read(model: BaseModel) -> set[str]:
    found = {f"{kind.__module__}.{kind.__qualname__}" for kind in type(model).__mro__}
    for name in model.model_fields_set:
        value = getattr(model, name)
        for item in value if isinstance(value, tuple) else (value,):
            if isinstance(item, BaseModel):
                found |= _read(item)
    return found


def _stored_models() -> set[str]:
    found: set[str] = set()
    package = Path(pyscribe.__file__).parent
    for path in package.rglob("*.py"):
        module = ".".join(path.relative_to(package.parent).with_suffix("").parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef) and any(
                isinstance(statement, ast.Assign)
                and ast.unparse(statement) == "model_config = STORED"
                for statement in node.body
            ):
                found.add(f"{module}.{node.name}")
    return found


@pytest.mark.parametrize(("model", "data"), FORMATS, ids=lambda case: getattr(case, "__name__", ""))
def test_fields_from_a_newer_version_are_ignored(
    model: type[BaseModel], data: dict[str, object]
) -> None:
    loaded = model.model_validate_json(json.dumps(_newer(data)))

    assert "added_in_a_later_version" not in loaded.model_dump_json()


def test_every_stored_model_is_read_with_fields_from_a_newer_version() -> None:
    read = set[str]().union(*(_read(model.model_validate(data)) for model, data in FORMATS))

    assert _stored_models() - read == set()
