from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakes import FakeHub
from nicegui import ui
from ui_checks import open_settings
from ui_harness import (
    Env,
    echo_play,
    element_of,
    has_marker,
    hides,
    is_enabled,
    page_env,
    reload_folder,
    sees,
    settle,
    start_recording,
    tip_texts,
    until,
)

from pyscribe.domain.transcription import ComputeDevice, preset
from pyscribe.engine.hub import Access
from pyscribe.ui.view.describe import device_choices


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_change_save_folder(env: Env, tmp_path: Path) -> None:
    env.dialogs.folder = tmp_path / "anderer Ordner"
    env.dialogs.folder.mkdir()

    await open_settings(env)

    env.user.find(marker="browse").click()
    await settle(env)

    await sees(env.user, "anderer Ordner")
    assert env.settings_store.load().save_dir == tmp_path / "anderer Ordner"
    assert env.store.folders.root == tmp_path / "anderer Ordner"


@pytest.mark.parametrize("marker", ["auto-transcribe", "diarize", "check-updates"])
async def test_switch_shows_the_saved_value_when_saving_fails(env: Env, marker: str) -> None:
    user = env.user
    user.find(marker="settings").click()
    await settle(env)

    env.settings_store.save_error = PermissionError("settings.json is read-only")
    user.find(marker=marker).click()
    await settle(env)

    await until(env, lambda: user.notify.contains("read-only"))
    [switch] = user.find(marker=marker).elements
    assert isinstance(switch, ui.switch)
    assert switch.value is True


@pytest.fixture
async def env_without_token(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, FakeHub(token=None)):
        yield e


async def test_a_missing_hugging_face_token_is_flagged_and_fixed_in_settings(
    env_without_token: Env,
) -> None:
    user = env_without_token.user
    await sees(user, marker="setup-needed")

    user.find(marker="settings").click()
    await settle(env_without_token)
    await sees(user, marker="speaker-setup")
    user.find(marker="hf-token").type("hf_fixture")
    user.find(marker="hf-save").click()

    await until(env_without_token, lambda: user.notify.contains("Speaker separation is ready"))
    await settle(env_without_token)
    await hides(user, marker="setup-needed")
    await hides(user, marker="speaker-setup")


async def test_the_first_model_download_is_announced(env: Env) -> None:
    await sees(env.user, marker="model-download")
    await sees(env.user, "about 1.6 GB")


@pytest.fixture
async def env_with_model(tmp_path: Path) -> AsyncIterator[Env]:
    distil = preset("english-distil")
    cached = {(distil.source, name) for name in distil.files}
    async for e in page_env(tmp_path, echo_play, FakeHub(cached=cached)):
        yield e


async def test_no_download_is_announced_for_a_model_that_is_there(env_with_model: Env) -> None:
    env = env_with_model
    await sees(env.user, marker="model-download")

    env.controller.transcription.set_language("en")
    reload_folder(env.user)
    await settle(env_with_model)

    await hides(env.user, marker="model-download")
    await sees(env.user, "Ready to record")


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
    user.find(marker="settings").click()
    await settle(env_rejecting_token)
    user.find(marker="hf-token").type("hf_mistyped")

    user.find(marker="hf-save").click()

    await until(env_rejecting_token, lambda: user.notify.contains("not valid"))
    assert rejecting_hub.stored == []
    await sees(user, marker="setup-needed")


async def test_opening_the_settings_shows_what_is_saved_now(env: Env) -> None:
    user = env.user
    env.controller.transcription.set_auto_transcribe(enabled=False)
    env.controller.summaries.set_tool_model("sonnet")

    await open_settings(env)

    assert has_marker(user, "settings-view")
    assert element_of(user, "auto-transcribe", ui.switch).value is False
    assert element_of(user, "summary-tool-model", ui.input).value == "sonnet"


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
    await settle(env)

    model = element_of(user, "model", ui.select)
    assert set(model.options) == {"english-distil", "english-parakeet", "multilingual-large-v3"}
    assert model.value == "english-distil"


async def test_a_changed_model_changes_the_model_note(env: Env) -> None:
    user = env.user
    await open_settings(env)
    assert preset("german-turbo").note in tip_texts(user)

    user.find(marker="model").click()
    user.find(preset("parakeet-cpu").label.split(" - ", 1)[-1]).click()
    await settle(env)

    assert env.controller.settings.transcription.options.model == "parakeet-cpu"
    assert preset("parakeet-cpu").note in tip_texts(user)
    assert preset("german-turbo").note not in tip_texts(user)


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
    await sees(user, marker="setup-needed")
    await open_settings(env_without_token)

    user.find(marker="diarize").click()
    await settle(env_without_token)

    assert not has_marker(user, "setup-needed")
    await hides(user, marker="speaker-setup")
    user.find(marker="diarize").click()
    await sees(user, marker="speaker-setup")


async def test_the_folder_can_only_be_changed_while_nothing_is_recorded(env: Env) -> None:
    await open_settings(env)
    assert is_enabled(env.user, "browse")

    await start_recording(env)
    assert not is_enabled(env.user, "browse")

    env.user.find(marker="stop").click()
    await settle(env)
    assert is_enabled(env.user, "browse")


async def test_a_settings_change_leaves_the_other_settings_controls_as_they_are(env: Env) -> None:
    await open_settings(env)
    switch = element_of(env.user, "auto-transcribe", ui.switch)

    env.user.find(marker="diarize").click()
    await settle(env)
    env.user.find(marker="auto-summarize").click()
    await settle(env)

    assert element_of(env.user, "auto-transcribe", ui.switch) is switch


async def test_the_settings_help_names_the_command_without_markup(env: Env) -> None:
    env.user.find(marker="settings").click()

    await sees(env.user, "the 'claude' command")
    await hides(env.user, "`")


async def test_the_two_tokens_are_told_apart(env_without_token: Env) -> None:
    env = env_without_token
    env.user.find(marker="settings").click()
    await settle(env_without_token)
    token = env.user.find(marker="hf-token").elements.pop()
    assert token.props["label"] == "Hugging Face token"

    env.controller.transcription.set_remote("http://worker.example.com:41738", "")
    _ = env.page.settings.content.refresh()
    await settle(env_without_token)

    assert env.user.find(marker="remote-token").elements.pop().props["label"] == "Worker token"


@pytest.mark.parametrize("way", ["click", "keydown.enter", "keydown.space.prevent"])
async def test_a_stored_hugging_face_token_can_be_replaced(env: Env, way: str) -> None:
    env.user.find(marker="settings").click()
    await settle(env)
    await sees(env.user, marker="hf-stored")
    await hides(env.user, marker="hf-token")

    env.user.find(marker="hf-replace").trigger(way)
    await settle(env)
    env.user.find(marker="hf-token").type("hf_replacement")
    env.user.find(marker="hf-save").click()

    await until(env, lambda: env.user.notify.contains("Speaker separation is ready"))
    assert env.controller._s.hub.token() == "hf_replacement"
    await settle(env)
    await hides(env.user, marker="hf-token")
    await sees(env.user, marker="hf-stored")


async def test_a_token_replacement_left_unfinished_keeps_the_stored_token(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle(env)
    env.user.find(marker="hf-replace").click()
    await sees(env.user, marker="hf-token")

    env.user.find(marker="settings-close").click()
    await settle(env)
    env.user.find(marker="settings").click()
    await settle(env)

    await sees(env.user, marker="hf-stored")
    await hides(env.user, marker="hf-token")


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
    platform: str, current: ComputeDevice, offered: set[ComputeDevice]
) -> None:
    assert set(device_choices(current, platform=platform)) == offered


async def test_the_settings_follow_a_recordings_steps_in_their_order(env: Env) -> None:
    await open_settings(env)

    names = [
        label.text
        for stage in sorted(env.user.find(marker="stage-name").elements, key=lambda e: e.id)
        for label in stage.descendants()
        if isinstance(label, ui.label)
    ]

    assert names == ["Record", "Transcribe", "Summarize", "Export", "Delete audio"]


async def test_done_is_the_settings_page_s_one_filled_button(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle(env)

    done = element_of(env.user, "settings-close", ui.button)
    [page] = env.user.find(marker="settings-view").elements
    filled = [e for e in page.descendants() if "ps-filled" in e.classes]

    assert filled == [done]
