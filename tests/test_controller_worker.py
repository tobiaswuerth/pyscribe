from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
from controller_harness import WORKER, running_controller, with_hub
from fakes import (
    FakeClock,
    FakeHub,
)

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.transcription import preset
from pyscribe.engine.hub import Access
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import LocalRunner
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.transcription import runner_for


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_remote_runner_uses_saved_url(controller: AppController) -> None:
    controller.transcription.set_remote(f" {WORKER} ", " key ")

    assert controller.settings.transcription.remote_url == WORKER
    assert controller.settings.transcription.backend == "remote"
    assert isinstance(
        runner_for(controller.settings.transcription, partial(LocalRunner, controller._s.engine)),
        RemoteRunner,
    )


def test_invalid_remote_url_is_rejected_when_saved(controller: AppController) -> None:
    with pytest.raises(ValueError, match="http"):
        controller.transcription.set_remote("gpu-box", "key")

    assert controller.settings.transcription.remote_url == ""
    assert controller.settings.transcription.backend == "local"


@pytest.mark.parametrize(
    "url",
    [
        "http://",
        "http://:41738",
        "http://gpu-box:port",
        "http://gpu-box:0",
        "http://gpu-box:65536",
        "http://[::1",
        "http://me:secret@gpu-box:41738",
        "http://gpu-box:41738/?a=1",
        "http://gpu-box:41738#",
        "http://gpu-box..lan:41738",
        f"http://{64 * 'g'}:41738",
    ],
)
def test_an_address_no_worker_can_have_is_refused_when_saved(
    controller: AppController, url: str
) -> None:
    with pytest.raises(ValueError, match=r"like http://gpu-box:41738\.$") as refused:
        controller.transcription.set_remote(url, "key")

    assert "secret" not in str(refused.value)
    assert controller.settings.transcription.backend == "local"


@pytest.mark.parametrize(
    "url", ["https://gpu-box.example", "http://[::1]:65535", "http://gpu-box:1/pyscribe/"]
)
def test_an_address_a_worker_can_have_is_saved(controller: AppController, url: str) -> None:
    controller.transcription.set_remote(url, "key")

    assert controller.settings.transcription.remote_url == url


@pytest.mark.parametrize("url", ["", "   "])
def test_the_remote_worker_needs_a_url(controller: AppController, url: str) -> None:
    with pytest.raises(ValueError, match="Enter the worker's URL"):
        controller.transcription.set_remote(url, "key")
    with pytest.raises(ValueError, match="Enter the worker's URL"):
        controller.transcription.set_backend("remote")

    assert controller.settings.transcription.backend == "local"
    assert controller.settings.transcription.remote_token == ""


def test_the_remote_backend_can_be_chosen_once_a_url_is_saved(controller: AppController) -> None:
    controller.transcription.set_remote(WORKER, "")
    controller.transcription.set_backend("local")

    controller.transcription.set_backend("remote")

    assert controller.settings.transcription.backend == "remote"


def test_speaker_separation_needs_a_hugging_face_token_before_queuing(
    controller: AppController, tmp_path: Path
) -> None:
    controller = with_hub(controller, FakeHub(token=None), tmp_path)
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()

    with pytest.raises(InvalidTransitionError, match=r"Hugging Face token.*Settings"):
        controller.actions.transcribe(run_id)
    controller.transcription.set_diarize(enabled=False)
    controller.actions.transcribe(run_id)  # without speaker separation no token is needed


def test_a_remote_worker_brings_its_own_hugging_face_token(
    controller: AppController, tmp_path: Path
) -> None:
    controller = with_hub(controller, FakeHub(token=None), tmp_path)
    assert not controller.speakers.setup().speakers_ready

    controller.transcription.set_remote(WORKER, "")

    assert controller.speakers.setup().speakers_ready


@pytest.mark.parametrize(
    ("access", "error"),
    [
        (Access.TERMS_NOT_ACCEPTED, r"accept.*huggingface\.co/pyannote/speaker-diarization"),
        (Access.REJECTED, r"not valid.*huggingface\.co/settings/tokens"),
    ],
)
def test_a_token_without_access_is_explained_and_not_stored(
    controller: AppController, tmp_path: Path, access: Access, error: str
) -> None:
    fake = FakeHub(token=None, access=access)
    controller = with_hub(controller, fake, tmp_path)

    with pytest.raises(ValueError, match=error):
        controller.speakers.connect(" hf_fixture ")
    assert fake.stored == []


def test_a_working_token_is_stored_and_speakers_are_ready(
    controller: AppController, tmp_path: Path
) -> None:
    fake = FakeHub(token=None)
    controller = with_hub(controller, fake, tmp_path)
    assert not controller.speakers.setup().speakers_ready

    controller.speakers.connect(" hf_fixture ")

    assert fake.stored == ["hf_fixture"]
    assert controller.speakers.setup().speakers_ready
    with pytest.raises(ValueError, match="Paste"):
        controller.speakers.connect("   ")


def test_setup_says_whether_the_model_is_downloaded(
    controller: AppController, tmp_path: Path
) -> None:
    fake = FakeHub()
    controller = with_hub(controller, fake, tmp_path)
    controller.transcription.set_language("en")
    distil = preset("english-distil")  # downloaded as is, no conversion
    *part, last = distil.files

    assert not controller.speakers.setup().model_ready
    fake.cached.update((distil.source, name) for name in part)
    assert not controller.speakers.setup().model_ready
    fake.cached.add((distil.source, last))
    setup = controller.speakers.setup()
    assert setup.model_ready
    assert setup.model.download_gb == 1.5


def test_a_worker_url_cannot_be_cleared_while_the_worker_is_in_use(
    controller: AppController,
) -> None:
    controller.transcription.set_remote(WORKER, "key")

    with pytest.raises(ValueError, match="Enter the worker's URL"):
        controller.transcription.set_remote("  ", "")

    assert controller.settings.transcription.remote_url == WORKER
    assert controller.settings.transcription.backend == "remote"


def test_a_remote_worker_downloads_no_model_on_this_pc(
    controller: AppController, tmp_path: Path
) -> None:
    controller = with_hub(controller, FakeHub(), tmp_path)
    assert not controller.speakers.setup().model_ready

    controller.transcription.set_remote(WORKER, "")

    assert controller.speakers.setup().model_ready
    controller.transcription.set_backend("local")
    assert not controller.speakers.setup().model_ready


def test_a_blank_worker_url_is_explained_when_the_audio_is_saved(
    controller: AppController,
) -> None:
    remote = controller.settings.transcription.model_copy(update={"backend": "remote"})
    controller._settings.save(controller.settings.model_copy(update={"transcription": remote}))
    controller.recording.start()

    saved = controller.recording.stop()

    assert saved.problem == (
        "The audio is saved but was not transcribed. Enter the worker's URL under Settings, "
        "or transcribe on this PC. Then press Transcribe."
    )
    with pytest.raises(InvalidTransitionError, match="Enter the worker's URL"):
        controller.actions.transcribe(saved.info.id)


def test_whether_a_token_is_stored_is_known(controller: AppController) -> None:
    assert controller.speakers.token_stored()
