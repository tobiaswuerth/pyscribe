"""What to transcribe with: model presets and per-job options."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AsrEngine(StrEnum):
    WHISPER = "faster-whisper"
    PARAKEET = "onnx-asr"


class ComputeDevice(StrEnum):
    CUDA = "cuda"
    CPU = "cpu"


class ModelPreset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    label: str
    engine: AsrEngine
    source: str
    """Hugging Face repo (Whisper, converted to CTranslate2 on first use) or onnx-asr model name."""
    needs_conversion: bool = False
    note: str = ""


PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="german-turbo",
        label="German - Whisper large-v3 turbo, German fine-tune",
        engine=AsrEngine.WHISPER,
        source="primeline/whisper-large-v3-turbo-german",
        needs_conversion=True,
        note="Best German accuracy measured (FLEURS); about 90x real time on a GPU, 3x on a "
        "desktop CPU. Writes 'ss' for 'ß'.",
    ),
    ModelPreset(
        id="swiss-german",
        label="Swiss German - Whisper large-v3, STT4SG fine-tune",
        engine=AsrEngine.WHISPER,
        source="matildecs/whisper-large-stt4sg",
        needs_conversion=True,
        note="Dialect speech written as Standard German. Expect rougher output.",
    ),
    ModelPreset(
        id="multilingual-large-v3",
        label="Multilingual - Whisper large-v3",
        engine=AsrEngine.WHISPER,
        source="Systran/faster-whisper-large-v3",
        note="Original OpenAI model: any language, writes 'ß'. Slower than German turbo.",
    ),
    ModelPreset(
        id="parakeet-cpu",
        label="German/European - Parakeet v3 (fastest on CPU)",
        engine=AsrEngine.PARAKEET,
        source="nemo-parakeet-tdt-0.6b-v3",
        note="About 14x real time on a CPU but less accurate; for slow machines. Always runs "
        "on the CPU.",
    ),
)

DEFAULT_PRESET = "german-turbo"


def preset(preset_id: str) -> ModelPreset:
    for candidate in PRESETS:
        if candidate.id == preset_id:
            return candidate
    known = ", ".join(p.id for p in PRESETS)
    msg = f"Unknown model preset {preset_id!r}. Choose one of: {known}."
    raise ValueError(msg)


class TranscriptionOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = DEFAULT_PRESET
    device: ComputeDevice = ComputeDevice.CUDA
    language: str = Field(default="de", min_length=2, max_length=8)
    diarize: bool = True
    min_speakers: int | None = Field(default=None, ge=1, le=20)
    max_speakers: int | None = Field(default=None, ge=1, le=20)

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        preset(value)
        return value

    @model_validator(mode="after")
    def _speaker_range(self) -> Self:
        low, high = self.min_speakers, self.max_speakers
        if low is not None and high is not None and low > high:
            msg = f"min_speakers ({low}) must not exceed max_speakers ({high})."
            raise ValueError(msg)
        return self
