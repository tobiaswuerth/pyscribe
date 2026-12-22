import json
from collections.abc import Callable
from pathlib import Path

import bench
import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf
from fleurs import Clip

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import PRESETS, ModelPreset
from pyscribe.engine.api import Report
from pyscribe.engine.hardware import Processor


@pytest.mark.parametrize("count", ["0", "-3", "many", "\u00b2"])
def test_the_benchmark_needs_at_least_one_clip(
    capsys: pytest.CaptureFixture[str], count: str
) -> None:
    def fetch_clips(*_args: object) -> list[Clip]:
        pytest.fail("the clips were fetched")

    with pytest.raises(SystemExit) as exited:
        bench.main(["--clips", count], fetch_clips=fetch_clips)

    assert exited.value.code == 2
    assert "--clips: must be a whole number of at least 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "problem"),
    [
        (["--presets", "whisper-huge"], "argument --presets: invalid choice: 'whisper-huge'"),
        (
            ["--language", "en", "--presets", "english-distil", "parakeet-cpu", "swiss-german"],
            "argument --presets: parakeet-cpu, swiss-german cannot transcribe en",
        ),
    ],
)
def test_presets_that_cannot_be_measured_are_refused_before_the_clips_are_fetched(
    capsys: pytest.CaptureFixture[str], options: list[str], problem: str
) -> None:
    def fetch_clips(*_args: object) -> list[Clip]:
        pytest.fail("the clips were fetched")

    with pytest.raises(SystemExit) as exited:
        bench.main(options, fetch_clips=fetch_clips)

    assert exited.value.code == 2
    assert problem in capsys.readouterr().err


class _Clock:
    def __init__(self, *, seconds_per_read: float) -> None:
        self._now = 0.0
        self._step = seconds_per_read

    def __call__(self) -> float:
        self._now += self._step
        return self._now


class _Hearing:
    def __init__(self, heard: str) -> None:
        self.heard = heard
        self.loaded: list[tuple[str, Processor]] = []
        self.languages: list[str] = []

    def load(self, preset: ModelPreset, device: Processor, report: Report) -> "_Hearing":
        report("Loading", 0.0)
        self.loaded.append((preset.id, device))
        return self

    def transcribe(
        self, audio: npt.NDArray[np.float32], language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        del audio
        on_progress(1.0)
        self.languages.append(language)
        return [Word(start=0.0, end=1.0, text=word) for word in self.heard.split()]


def two_clips(folder: Path) -> Callable[[str, int], list[Clip]]:
    path = folder / "clip.wav"
    sf.write(path, np.zeros(16_000, dtype=np.float32), 16_000)

    def fetch(language: str, count: int) -> list[Clip]:
        assert language == "de"
        return [Clip(path, "Die Straße bleibt lang."), Clip(path, "Alles bleibt grün")][:count]

    return fetch


def test_the_benchmark_reports_the_error_rate_and_speed_of_each_preset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hearing = _Hearing("die strasse bleibt lang")
    results = tmp_path / "out" / "results"

    bench.main(
        ["--presets", "parakeet-cpu", "--device", "cpu", "--clips", "2"],
        fetch_clips=two_clips(tmp_path),
        load=hearing.load,
        results=results,
        clock=_Clock(seconds_per_read=0.5),
    )

    line = json.loads(capsys.readouterr().out)
    assert line == {
        "language": "de",
        "preset": "parakeet-cpu",
        "device": "cpu",
        "clips": 2,
        "wer": 0.4286,
        "rtfx": 4.0,
    }
    stored = json.loads((results / "de-parakeet-cpu-cpu.json").read_text(encoding="utf-8"))
    assert stored == {**line, "hyps": ["die strasse bleibt lang", "die strasse bleibt lang"]}
    assert hearing.loaded == [("parakeet-cpu", Processor.CPU)]
    warm_up, clips_heard = 1, 2
    assert hearing.languages == ["de"] * (warm_up + clips_heard)


def test_the_benchmark_measures_every_preset_of_the_language_on_the_gpu_by_default(
    tmp_path: Path,
) -> None:
    hearing = _Hearing("hallo")

    bench.main(
        ["--clips", "1"],
        fetch_clips=two_clips(tmp_path),
        load=hearing.load,
        results=tmp_path / "results",
        clock=_Clock(seconds_per_read=1),
    )

    assert hearing.loaded == [(p.id, Processor.CUDA) for p in PRESETS if "de" in p.languages]
