from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import av
import numpy as np

from pyscribe.domain.transcription import ModelPreset
from pyscribe.engine.models import Converter
from pyscribe.engine.whisper import ModelFactory, WhisperLibs, pipeline_loader

FRAME_SAMPLES = 1024


@dataclass
class FakeSegment:
    start: float
    end: float
    tokens: list[str] | None = None
    timestamps: list[float] | None = None
    words: list[SimpleNamespace] | None = None


class FakeAsr:
    def __init__(self, segments: list[FakeSegment]) -> None:
        self.segments = segments
        self.calls: list[tuple[object, int, int]] = []

    def recognize(
        self, audio: object, *, sample_rate: int, batch_size: int
    ) -> Iterator[FakeSegment]:
        self.calls.append((audio, sample_rate, batch_size))
        return iter(self.segments)


class FakeOnnxModel:
    def __init__(self, asr: FakeAsr) -> None:
        self.asr = asr
        self.vad_calls: list[object] = []

    def with_vad(self, vad: object) -> Self:
        self.vad_calls.append(vad)
        return self

    def with_timestamps(self) -> FakeAsr:
        return self.asr


class FakeOnnxAsr:
    def __init__(self, asr: FakeAsr) -> None:
        self.model = FakeOnnxModel(asr)
        self.model_loads: list[tuple[str, dict[str, object]]] = []
        self.vad_loads: list[tuple[str, dict[str, object]]] = []

    def load_model(self, name: str, **options: object) -> FakeOnnxModel:
        self.model_loads.append((name, options))
        return self.model

    def load_vad(self, name: str, **options: object) -> str:
        self.vad_loads.append((name, options))
        return f"vad:{name}"


@dataclass
class FakeDeviceModel:
    on_device: bool = True

    @property
    def model_is_loaded(self) -> bool:
        return self.on_device

    def load_model(self) -> None:
        self.on_device = True

    def unload_model(self, *, to_cpu: bool) -> None:
        assert to_cpu, "a model unloaded entirely would have to be read from disk again"
        self.on_device = False


@dataclass
class FakeWhisperModel:
    path: str
    device: str
    compute_type: str
    model: FakeDeviceModel = field(default_factory=FakeDeviceModel, compare=False)


class FakeWhisperPipeline:
    def __init__(self, model: FakeWhisperModel) -> None:
        self.model = model
        self.calls: list[tuple[object, dict[str, object]]] = []
        self.segments: list[FakeSegment] = []
        self.on_device_while_running: list[bool] = []
        self.failure: Exception | None = None

    def transcribe(self, audio: object, **options: object) -> tuple[Iterable[FakeSegment], str]:
        self.calls.append((audio, options))
        return self._running(), "info"

    def _running(self) -> Iterator[FakeSegment]:
        for segment in self.segments:
            self.on_device_while_running.append(self.model.model.on_device)
            if self.failure is not None:
                raise self.failure
            yield segment


class FakeStreams:
    def __init__(self, rates: list[int | None]) -> None:
        self.audio = [SimpleNamespace(codec_context=SimpleNamespace(rate=rate)) for rate in rates]


class FakePacket:
    def __init__(self, frames: list[av.AudioFrame], error: Exception | None = None) -> None:
        self._frames = frames
        self._error = error

    def decode(self) -> list[av.AudioFrame]:
        if self._error is not None:
            raise self._error
        return self._frames


class FakeContainer:
    def __init__(
        self,
        packets: list[FakePacket],
        *,
        rates: list[int | None],
        duration: int | None = None,
        size: int | None = None,
    ) -> None:
        self.streams = FakeStreams(rates)
        self.duration = duration
        self.size = size
        self._packets = packets

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        return None

    def demux(self, *, audio: int) -> Iterator[FakePacket]:
        assert audio == 0
        return iter(self._packets)


def audio_frame() -> av.AudioFrame:
    frame = av.AudioFrame.from_ndarray(
        np.full((1, FRAME_SAMPLES), 0.25, dtype=np.float32), format="flt", layout="mono"
    )
    frame.sample_rate = 16_000
    return frame


def fake_whisper_libs(
    converted: list[tuple[ModelPreset, object]],
    created: list[FakeWhisperPipeline],
    *,
    load_cublas: Callable[[], None] = lambda: None,
    model: ModelFactory[FakeWhisperModel] = FakeWhisperModel,
    convert: Converter | None = None,
) -> WhisperLibs:
    def pipeline(wrapped: object) -> FakeWhisperPipeline:
        assert isinstance(wrapped, FakeWhisperModel)
        created.append(FakeWhisperPipeline(wrapped))
        return created[-1]

    def ensure_converted(wanted: ModelPreset, converter: Converter) -> str:
        converted.append((wanted, converter))
        if convert is not None:
            converter(wanted.source, Path("/models"))
        return f"/models/{wanted.id}"

    return WhisperLibs(
        load=pipeline_loader(model, pipeline),
        ensure_converted=ensure_converted,
        load_cublas=load_cublas,
        fetch=no_fetch,
        convert=convert or no_fetch,
    )


def no_fetch(*_: object) -> None:
    """Fetch nothing, as for a model already on this computer."""


def no_report(*_: object) -> None:
    pass
