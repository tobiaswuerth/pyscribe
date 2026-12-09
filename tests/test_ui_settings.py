"""The settings dialog: what it shows, saves, hides and warns about."""

import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakes import FakeHub, read_only_settings
from nicegui import ui
from ui_checks import open_settings
from ui_harness import (
    Env,
    echo_play,
    element_of,
    has_marker,
    is_enabled,
    label_texts,
    page_env,
    settle,
    start_recording,
    until,
)

from pyscribe.domain.transcription import PRESETS, ComputeDevice, preset
from pyscribe.engine.hub import Access
from pyscribe.ui.view.describe import device_choices


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_change_save_folder(env: Env, tmp_path: Path) -> None:
    env.dialogs.folder = tmp_path / "anderer Ordner"
    env.dialogs.folder.mkdir()  # folder dialogs only return existing folders

    env.user.find(marker="browse").click()
    await settle()

    await env.user.should_see("anderer Ordner")
    assert env.settings_store.load().save_dir == tmp_path / "anderer Ordner"
    assert env.store.folders.root == tmp_path / "anderer Ordner"


async def test_switch_shows_the_saved_value_when_saving_fails(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    user.find(marker="settings").click()
    await settle()

    monkeypatch.setattr(env.settings_store, "save", read_only_settings)
    user.find(marker="diarize").click()
    await settle()

    assert user.notify.contains("read-only")
    [switch] = user.find(marker="diarize").elements
    assert isinstance(switch, ui.switch)
    assert switch.value is True  # what is saved, not what was clicked


@pytest.fixture
async def env_without_token(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, FakeHub(token=None)):
        yield e


async def test_a_missing_hugging_face_token_is_flagged_and_fixed_in_settings(
    env_without_token: Env,
) -> None:
    user = env_without_token.user
    await user.should_see(marker="setup-needed")

    user.find(marker="setup-needed").click()
    await settle()
    await user.should_see(marker="speaker-setup")
    user.find(marker="hf-token").type("hf_fixture")
    user.find(marker="hf-save").click()

    await until(lambda: user.notify.contains("Speaker separation is ready"), deadline_s=10)
    await settle()
    await user.should_not_see(marker="setup-needed")
    await user.should_not_see(marker="speaker-setup")


async def test_the_first_model_download_is_announced(env: Env) -> None:
    await env.user.should_see(marker="model-download")
    await env.user.should_see("about 1.6 GB")


@pytest.fixture
async def env_with_model(tmp_path: Path) -> AsyncIterator[Env]:
    cached = {("distil-whisper/distil-large-v3.5-ct2", "model.bin")}
    async for e in page_env(tmp_path, echo_play, FakeHub(cached=cached)):
        yield e


async def test_no_download_is_announced_for_a_model_that_is_there(env_with_model: Env) -> None:
    env = env_with_model
    await env.user.should_see(marker="model-download")  # the default model is not downloaded

    env.controller.transcription.set_language("en")
    env.user.find(marker="refresh-runs").click()
    await settle()

    await env.user.should_not_see(marker="model-download")
    await env.user.should_see("Ready to record")


@pytest.fixture
def rejecting_hub() -> FakeHub:
    return FakeHub(token=None, access=Access.REJECTED)


@pytest.fixture
async def env_rejecting_token(tmp_path: Path, rejecting_hub: FakeHub) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, rejecting_hub):
        yield e


async def test_a_rejected_hugging_face_token_is_explained_and_not_stored(
    env_rejecting_token: Env, rejecting_hub: FakeHub
) -> None:
    user = env_rejecting_token.user
    user.find(marker="setup-needed").click()
    await settle()
    user.find(marker="hf-token").type("hf_mistyped")

    user.find(marker="hf-save").click()

    await until(lambda: user.notify.contains("not valid"), deadline_s=10)
    assert rejecting_hub.stored == []
    await user.should_see(marker="setup-needed")


async def test_opening_the_settings_shows_what_is_saved_now(env: Env) -> None:
    user = env.user
    env.controller.transcription.set_auto_transcribe(enabled=False)
    env.controller.summaries.set_model("sonnet")

    await open_settings(env)

    assert env.page.settings.box.value  # the dialog itself is always in the page; this is open
    assert element_of(user, "auto-transcribe", ui.switch).value is False
    assert element_of(user, "summary-model", ui.select).value == "sonnet"


async def test_a_changed_language_changes_the_model_choices(env: Env) -> None:
    user = env.user
    await open_settings(env)
    assert set(element_of(user, "model", ui.select).options) == {
        "german-turbo",
        "swiss-german",
        "parakeet-cpu",
        "multilingual-large-v3",
    }

    user.find(marker="language").click()
    user.find("English").click()
    await settle()

    model = element_of(user, "model", ui.select)
    assert set(model.options) == {"english-distil", "english-parakeet", "multilingual-large-v3"}
    assert model.value == "english-distil"


async def test_a_changed_model_changes_the_model_note(env: Env) -> None:
    user = env.user
    await open_settings(env)
    assert preset("german-turbo").note in label_texts(user)

    user.find(marker="model").click()
    user.find(preset("parakeet-cpu").label).click()
    await settle()

    assert env.controller.settings.transcription.options.model == "parakeet-cpu"
    assert preset("parakeet-cpu").note in label_texts(user)
    assert preset("german-turbo").note not in label_texts(user)
    assert PRESETS[2].id == "parakeet-cpu"


async def test_the_hugging_face_token_is_hidden_until_toggled(env_without_token: Env) -> None:
    user = env_without_token.user
    await open_settings(env_without_token)
    token = element_of(user, "hf-token", ui.input)
    assert token.props["type"] == "password"

    user.find("visibility_off").click()
    assert token.props["type"] == "text"
    user.find("visibility").click()
    assert token.props["type"] == "password"


async def test_the_setup_chip_goes_when_a_setting_makes_speakers_ready(
    env_without_token: Env,
) -> None:
    user = env_without_token.user
    await user.should_see(marker="setup-needed")
    await open_settings(env_without_token)

    user.find(marker="diarize").click()
    await settle()

    assert not has_marker(user, "setup-needed")


async def test_the_folder_can_only_be_changed_while_nothing_is_recorded(env: Env) -> None:
    assert is_enabled(env.user, "browse")

    await start_recording(env)
    assert not is_enabled(env.user, "browse")

    env.user.find(marker="stop").click()
    await settle()
    assert is_enabled(env.user, "browse")


async def test_a_settings_change_leaves_the_other_settings_controls_as_they_are(env: Env) -> None:
    await open_settings(env)
    switch = element_of(env.user, "auto-transcribe", ui.switch)

    env.user.find(marker="diarize").click()
    await settle()

    assert element_of(env.user, "auto-transcribe", ui.switch) is switch


async def test_the_settings_help_names_the_command_without_markup(env: Env) -> None:
    env.user.find(marker="settings").click()

    await env.user.should_see("the 'claude' command")
    await env.user.should_not_see("`")


async def test_the_two_tokens_are_told_apart(env_without_token: Env) -> None:
    env = env_without_token
    env.user.find(marker="settings").click()
    await settle()
    token = env.user.find(marker="hf-token").elements.pop()
    assert token.props["label"] == "Hugging Face token"

    env.controller.transcription.set_remote("http://worker.example.com:41738", "")
    _ = env.page.settings.content.refresh()
    await settle()

    assert env.user.find(marker="remote-token").elements.pop().props["label"] == "Worker token"


async def test_a_stored_hugging_face_token_can_be_replaced(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle()
    await env.user.should_see(marker="hf-stored")
    await env.user.should_not_see(marker="hf-token")

    env.user.find(marker="hf-replace").click()
    await settle()
    env.user.find(marker="hf-token").type("hf_replacement")
    env.user.find(marker="hf-save").click()

    await until(lambda: env.user.notify.contains("Speaker separation is ready"), deadline_s=10)
    assert env.controller._s.hub.token() == "hf_replacement"
    await settle()
    await env.user.should_not_see(marker="hf-token")
    await env.user.should_see(marker="hf-stored")


@pytest.mark.parametrize(
    ("platform", "current", "offered"),
    [
        ("darwin", ComputeDevice.CPU, {ComputeDevice.CPU}),
        ("darwin", ComputeDevice.CUDA, {ComputeDevice.CPU, ComputeDevice.CUDA}),
        ("win32", ComputeDevice.CPU, {ComputeDevice.CPU, ComputeDevice.CUDA}),
        ("linux", ComputeDevice.CUDA, {ComputeDevice.CPU, ComputeDevice.CUDA}),
    ],
)
def test_the_graphics_card_is_not_offered_where_it_can_never_work(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    current: ComputeDevice,
    offered: set[ComputeDevice],
) -> None:
    monkeypatch.setattr(sys, "platform", platform)

    assert set(device_choices(current)) == offered
