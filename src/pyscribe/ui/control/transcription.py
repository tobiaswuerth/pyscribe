"""How recordings are transcribed: where, on which device, in which language, with which model."""

from collections.abc import Callable

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.transcription import (
    LANGUAGES,
    PRESETS,
    ComputeDevice,
    ModelPreset,
    TranscriptionOptions,
    default_preset,
    preset,
)
from pyscribe.engine.hub import TERMS_URL, TOKENS_URL, Access, HuggingFace
from pyscribe.jobs.remote import RemoteRunner, check_worker_url
from pyscribe.jobs.runners import Runner
from pyscribe.storage.settings import Backend, TranscriptionSettings
from pyscribe.ui.control.state import SettingsKeeper
from pyscribe.ui.control.views import Setup

NEEDS_WORKER_URL = "Enter the worker's URL under Settings, or transcribe on this PC."


def presets_for(language: str) -> list[ModelPreset]:
    """List the models that transcribe the language."""
    return [p for p in PRESETS if language in p.languages]


def runner_for(settings: TranscriptionSettings, local: Callable[[], Runner]) -> Runner:
    """Return what runs a transcription where the settings say: this PC or the remote worker."""
    if settings.backend == "remote":
        if not settings.remote_url:
            raise InvalidTransitionError(NEEDS_WORKER_URL)
        return RemoteRunner(settings.remote_url, settings.remote_token)
    return local()


class TranscriptionChoices:
    """Changes to the transcription settings, each saved at once."""

    def __init__(self, settings: SettingsKeeper) -> None:
        self._settings = settings

    def set_backend(self, backend: Backend) -> None:
        if backend == "remote" and not self._settings.current.transcription.remote_url:
            raise ValueError(NEEDS_WORKER_URL)
        self._update(settings={"backend": backend})

    def set_device(self, device: ComputeDevice) -> None:
        """Choose GPU or CPU; a remote worker transcribes on the device chosen here too."""
        self._update(options={"device": device})

    def set_model(self, model: str) -> None:
        self._update(options={"model": model})

    def set_language(self, language: str) -> None:
        """Switch language; a model that does not speak it is replaced by the language's default."""
        options: dict[str, object] = {"language": language}
        if (
            language in LANGUAGES
            and language not in preset(self._settings.current.transcription.options.model).languages
        ):
            options["model"] = default_preset(language)
        self._update(options=options)

    def set_diarize(self, *, enabled: bool) -> None:
        self._update(options={"diarize": enabled})

    def set_auto_transcribe(self, *, enabled: bool) -> None:
        self._update(settings={"auto_transcribe": enabled})

    def set_remote(self, url: str, token: str) -> None:
        """Save the worker and transcribe on it from now on."""
        url = url.strip()
        if not url:
            raise ValueError(NEEDS_WORKER_URL)
        check_worker_url(url)
        self._update(
            settings={"backend": "remote", "remote_url": url, "remote_token": token.strip()}
        )

    def _update(
        self, *, settings: dict[str, object] | None = None, options: dict[str, object] | None = None
    ) -> None:
        current = self._settings.current.transcription
        new_options = TranscriptionOptions.model_validate(
            current.options.model_dump() | (options or {})
        )
        transcription = TranscriptionSettings.model_validate(
            current.model_dump() | (settings or {}) | {"options": new_options}
        )
        self._settings.update(transcription=transcription)


class SpeakerSetup:
    """What a local transcription needs: the model's files, and a token to separate speakers."""

    def __init__(self, hub: HuggingFace, settings: SettingsKeeper) -> None:
        self._hub = hub
        self._settings = settings

    def setup(self) -> Setup:
        transcription = self._settings.current.transcription
        options = transcription.options
        local = transcription.backend == "local"
        return Setup(
            model=preset(options.model),
            model_ready=not local or self._hub.model_ready(preset(options.model)),
            speakers_ready=not (local and options.diarize) or self._hub.token() is not None,
        )

    def token_stored(self) -> bool:
        return self._hub.token() is not None

    def connect(self, token: str) -> None:
        """Check that the token may download the speaker model, then store it."""
        token = token.strip()
        if not token:
            msg = f"Paste a Hugging Face access token (create one at {TOKENS_URL})."
            raise ValueError(msg)
        access = self._hub.check_access(token)
        if access is Access.TERMS_NOT_ACCEPTED:
            msg = (
                "The token works, but its account has not accepted the speaker model's terms "
                f"yet: open {TERMS_URL}, accept them, then check again. A fine-grained token also "
                "needs read access to public gated repos."
            )
            raise ValueError(msg)
        if access is Access.REJECTED:
            msg = f"Hugging Face says this token is not valid. Create a read token at {TOKENS_URL}."
            raise ValueError(msg)
        self._hub.store_token(token)
