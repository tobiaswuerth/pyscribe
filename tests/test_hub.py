from pathlib import Path

import httpx2
import huggingface_hub
import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from pyscribe.domain.transcription import DIARIZATION_REPO, preset
from pyscribe.engine.hub import Access, HubError, HuggingFace, stored_token
from pyscribe.engine.models import whisper_model_path

HUB_LOGIN = "hf_fixture"


def _response(status: int) -> httpx2.Response:
    return httpx2.Response(status, request=httpx2.Request("GET", "https://huggingface.co/api"))


@pytest.mark.parametrize(
    ("error", "access"),
    [
        (None, Access.GRANTED),
        (GatedRepoError("gated", response=_response(403)), Access.TERMS_NOT_ACCEPTED),
        (GatedRepoError("invalid token", response=_response(401)), Access.REJECTED),
        (RepositoryNotFoundError("no access", response=_response(401)), Access.REJECTED),
    ],
)
def test_hugging_face_answers_become_access_states(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None, access: Access
) -> None:
    asked: list[tuple[str, object]] = []

    def auth_check(repo_id: str, *, token: object) -> None:
        asked.append((repo_id, token))
        if error is not None:
            raise error

    monkeypatch.setattr(huggingface_hub, "auth_check", auth_check)

    assert HuggingFace().check_access(HUB_LOGIN) is access
    assert asked == [(DIARIZATION_REPO, HUB_LOGIN)]


def test_an_unreachable_hugging_face_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    def auth_check(repo_id: str, *, token: object) -> None:
        del repo_id, token
        msg = "service unavailable"
        raise HfHubHTTPError(msg, response=_response(503))

    monkeypatch.setattr(huggingface_hub, "auth_check", auth_check)

    with pytest.raises(HubError, match="Could not reach Hugging Face"):
        HuggingFace().check_access(HUB_LOGIN)


def test_storing_the_token_logs_in_to_hugging_face_anew_without_git_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def login(**options: object) -> None:
        calls.append(options)

    monkeypatch.setattr(huggingface_hub, "login", login)

    HuggingFace().store_token(HUB_LOGIN)

    assert calls == [
        {"token": HUB_LOGIN, "add_to_git_credential": False, "skip_if_logged_in": False}
    ]


def test_the_stored_token_is_the_one_hugging_face_tools_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_fictional")

    assert stored_token() == "hf_fictional"


def test_a_downloaded_model_is_found_in_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    distil, parakeet = preset("english-distil"), preset("english-parakeet")
    present = {(distil.source, name) for name in distil.files}
    present |= {(parakeet.cache_repo, "encoder-model.int8.onnx")}

    def lookup(repo_id: str, filename: str) -> str | None:
        return "path/in/cache" if (repo_id, filename) in present else None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)

    assert HuggingFace().model_ready(distil)
    assert not HuggingFace().model_ready(parakeet)


def test_a_converted_model_is_ready_once_its_folder_is_complete(tmp_path: Path) -> None:
    turbo = preset("german-turbo")
    hub = HuggingFace(models_root=tmp_path)
    assert not hub.model_ready(turbo)

    folder = Path(whisper_model_path(turbo, root=tmp_path))
    folder.mkdir(parents=True)
    (folder / "model.bin").write_bytes(b"weights")

    assert hub.model_ready(turbo)
