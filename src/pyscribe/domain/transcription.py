from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator, model_validator

from pyscribe.domain.formats import STORED


class AsrEngine(StrEnum):
    WHISPER = "faster-whisper"
    PARAKEET = "onnx-asr"


LANGUAGES = {"de": "German", "en": "English"}
"""The keys are Whisper language codes."""
DIARIZATION_REPO = "pyannote/speaker-diarization-community-1"
"""Gated on Hugging Face (free account, accepted terms, token)."""
DIARIZATION_WEIGHTS = "*.bin"
DIARIZATION_FILE = "embedding/pytorch_model.bin"
"""Its presence in the Hugging Face cache means the speaker model is downloaded."""


class ComputeDevice(StrEnum):
    CUDA = "cuda"
    CPU = "cpu"


class ModelPreset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    label: str
    name: str
    engine: AsrEngine
    source: str
    """Hugging Face repo (Whisper, converted to CTranslate2 on first use) or onnx-asr model name."""
    languages: tuple[str, ...]
    """Languages from LANGUAGES this model transcribes well."""
    download_gb: float
    cache_repo: str = ""
    """Hugging Face repo the files land in, if it differs from `source`."""
    cache_file: str = "model.bin"
    """A file whose presence in the Hugging Face cache means the model is downloaded."""
    needs_conversion: bool = False
    weights: str = "model.bin"
    """The files of the repo that make up the download, as a glob: what its library loads."""
    note: str = ""


PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="german-turbo",
        label="German - Whisper large-v3 turbo, German fine-tune",
        name="Whisper large-v3 turbo, German fine-tune",
        engine=AsrEngine.WHISPER,
        source="primeline/whisper-large-v3-turbo-german",
        languages=("de",),
        download_gb=1.6,
        needs_conversion=True,
        weights="*.safetensors",
        note="Best German accuracy measured (FLEURS); about 90x real time on a GPU, 3x on a "
        "desktop CPU. Writes 'ss' for 'ß'.",
    ),
    ModelPreset(
        id="swiss-german",
        label="Swiss German - Whisper large-v3, STT4SG fine-tune",
        name="Whisper large-v3, STT4SG fine-tune",
        engine=AsrEngine.WHISPER,
        source="matildecs/whisper-large-stt4sg",
        languages=("de",),
        download_gb=6.2,
        needs_conversion=True,
        weights="*.safetensors",
        note="Dialect speech written as Standard German. Expect rougher output.",
    ),
    ModelPreset(
        id="parakeet-cpu",
        label="German - Parakeet v3 (fastest on CPU)",
        name="Parakeet v3 (fastest on CPU)",
        engine=AsrEngine.PARAKEET,
        source="nemo-parakeet-tdt-0.6b-v3",
        languages=("de",),
        download_gb=0.7,
        cache_repo="istupakov/parakeet-tdt-0.6b-v3-onnx",
        cache_file="encoder-model.int8.onnx",
        weights="*.int8.onnx",
        note="About 14x real time on a CPU but less accurate; for slow machines. Always runs "
        "on the CPU.",
    ),
    ModelPreset(
        id="english-distil",
        label="English - Distil-Whisper large-v3.5",
        name="Distil-Whisper large-v3.5",
        engine=AsrEngine.WHISPER,
        source="distil-whisper/distil-large-v3.5-ct2",
        languages=("en",),
        download_gb=1.5,
        note="Best English speed for its accuracy (FLEURS); about 100x real time on a GPU, "
        "2.7x on a desktop CPU.",
    ),
    ModelPreset(
        id="english-parakeet",
        label="English - Parakeet v2 (fastest on CPU)",
        name="Parakeet v2 (fastest on CPU)",
        engine=AsrEngine.PARAKEET,
        source="nemo-parakeet-tdt-0.6b-v2",
        languages=("en",),
        download_gb=0.7,
        cache_repo="istupakov/parakeet-tdt-0.6b-v2-onnx",
        cache_file="encoder-model.int8.onnx",
        weights="*.int8.onnx",
        note="About 12x real time on a CPU but less accurate; writes numbers as words and keeps "
        "filler words. Always runs on the CPU.",
    ),
    ModelPreset(
        id="multilingual-large-v3",
        label="Multilingual - Whisper large-v3",
        name="Whisper large-v3",
        engine=AsrEngine.WHISPER,
        source="Systran/faster-whisper-large-v3",
        languages=("de", "en"),
        download_gb=3.1,
        note="Original OpenAI model, slightly more accurate in English than Distil but a third "
        "of its speed. Writes 'ß'.",
    ),
)
DEFAULT_PRESET = "german-turbo"
_DEFAULT_PRESETS = {"de": DEFAULT_PRESET, "en": "english-distil"}
_PRESET_IDS = frozenset(p.id for p in PRESETS)


def default_preset(language: str) -> str:
    return _DEFAULT_PRESETS[language]


def preset(preset_id: str) -> ModelPreset:
    for candidate in PRESETS:
        if candidate.id == preset_id:
            return candidate
    known = ", ".join(p.id for p in PRESETS)
    msg = f"Unknown model preset {preset_id!r}. Choose one of: {known}."
    raise ValueError(msg)


class TranscriptionOptions(BaseModel):
    model_config = STORED

    language: str = "de"
    model: str = DEFAULT_PRESET
    device: ComputeDevice = ComputeDevice.CUDA
    diarize: bool = True
    """The number of voices is always found automatically."""

    @model_validator(mode="before")
    @classmethod
    def _missing_from_the_other(cls, data: object) -> object:
        # The defaults of the two depend on each other: a setting of a newer version that is left
        # out must not make the other one unusable.
        if not isinstance(data, Mapping):
            return data
        language, model = data.get("language"), data.get("model")
        if "model" not in data and isinstance(language, str) and language in _DEFAULT_PRESETS:
            return {**data, "model": default_preset(language)}
        if "language" not in data and isinstance(model, str) and model in _PRESET_IDS:
            return {**data, "language": preset(model).languages[0]}
        return data

    @field_validator("model")
    @classmethod
    def _known_model_of_the_language(cls, value: str, info: ValidationInfo[None]) -> str:
        # Here, not on the whole, so that a model that cannot take the language is the setting a
        # loader drops; `language` is declared first for it.
        chosen = preset(value)
        language = info.data.get("language")
        if language is not None and language not in chosen.languages:
            msg = f"{chosen.label} does not transcribe {LANGUAGES[language]}."
            raise ValueError(msg)
        return value

    @field_validator("language")
    @classmethod
    def _known_language(cls, value: str) -> str:
        if value not in LANGUAGES:
            msg = f"Unknown language {value!r}. Choose one of: {', '.join(LANGUAGES)}."
            raise ValueError(msg)
        return value
