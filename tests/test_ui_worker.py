from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakes import FakeHub
from nicegui import ui
from ui_checks import choose_remote, open_settings
from ui_harness import (
    Env,
    echo_play,
    element_of,
    has_marker,
    hides,
    label_texts,
    page_env,
    reload_folder,
    sees,
    settle,
    until,
)

from pyscribe.domain.transcription import ComputeDevice


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_settings_switch_to_remote_worker(env: Env) -> None:
    user = env.user
    user.find(marker="settings").click()
    await settle(env)
    user.find(marker="backend").click()
    user.find("Remote worker").click()
    await settle(env)
    assert env.controller.settings.transcription.backend == "local"
    await sees(user, marker="remote-url")
    user.find(marker="remote-url").type("http://gpu-box:41738")
    await settle(env)
    user.find(marker="remote-token").type("abc")
    await settle(env)
    user.find(marker="remote-save").click()
    await settle(env)

    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.remote_url, saved.remote_token) == (
        "remote",
        "http://gpu-box:41738",
        "abc",
    )


async def test_choosing_this_pc_again_drops_the_worker_typed_unsaved(env: Env) -> None:
    user = env.user
    user.find(marker="settings").click()
    await settle(env)
    user.find(marker="backend").click()
    user.find("Remote worker").click()
    await settle(env)
    user.find(marker="remote-url").type("http://gpu-box:41738")
    await settle(env)

    user.find(marker="backend").click()
    user.find("This PC").click()
    await settle(env)
    user.find(marker="settings-close").click()
    await settle(env)

    assert not user.notify.contains("not saved yet")
    assert env.settings_store.load().transcription.remote_url == ""


async def test_a_saved_worker_is_chosen_again_at_once(env: Env) -> None:
    env.controller.transcription.set_remote("http://gpu-box:41738", "abc")
    env.controller.transcription.set_backend("local")
    user = env.user
    user.find(marker="settings").click()
    await settle(env)

    user.find(marker="backend").click()
    user.find("Remote worker").click()
    await settle(env)

    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.remote_url) == ("remote", "http://gpu-box:41738")


async def test_remote_worker_and_device_are_chosen_separately(env: Env) -> None:
    user = env.user
    env.controller.transcription.set_remote("http://gpu-box:41738", "")
    user.find(marker="settings").click()
    await settle(env)

    user.find(marker="compute-device").click()
    user.find("Processor (CPU)").click()
    await settle(env)

    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.options.device) == ("remote", ComputeDevice.CPU)
    await sees(user, marker="remote-url")


async def test_invalid_worker_url_is_explained_and_kept_for_fixing(env: Env) -> None:
    user = env.user
    user.find(marker="settings").click()
    await settle(env)
    user.find(marker="backend").click()
    user.find("Remote worker").click()
    await settle(env)
    user.find(marker="remote-url").type("gpu-box:41738")
    await settle(env)

    user.find(marker="remote-save").click()
    await settle(env)

    await until(env, lambda: user.notify.contains("must start with http"))
    [field] = user.find(marker="remote-url").elements
    assert isinstance(field, ui.input)
    assert field.value == "gpu-box:41738"


@pytest.fixture
async def env_without_token(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, FakeHub(token=None)):
        yield e


async def test_the_worker_token_is_hidden_until_toggled(env: Env) -> None:
    user = env.user
    await open_settings(env)
    user.find(marker="backend").click()
    user.find("Remote worker").click()
    await settle(env)
    token = element_of(user, "remote-token", ui.input)
    assert token.props["type"] == "password"

    user.find("visibility_off").click()
    assert token.props["type"] == "text"
    user.find("visibility").click()
    assert token.props["type"] == "password"


async def test_choosing_the_remote_worker_saves_nothing_until_its_url_is_saved(env: Env) -> None:
    await choose_remote(env)

    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.remote_url) == ("local", "")
    assert element_of(env.user, "backend", ui.select).value == "remote"
    assert "Enter the worker's URL and press Save to transcribe on the worker." in label_texts(
        env.user
    )


async def test_saving_the_worker_without_a_url_is_refused_with_a_message(env: Env) -> None:
    await choose_remote(env)

    env.user.find(marker="remote-save").click()
    await settle(env)

    await until(env, lambda: env.user.notify.contains("Enter the worker's URL"))
    assert env.settings_store.load().transcription.backend == "local"


async def test_saving_the_worker_says_so_and_switches_to_it(env: Env) -> None:
    await sees(env.user, marker="model-download")
    await choose_remote(env)
    env.user.find(marker="remote-url").type("http://gpu-box:41738")
    env.user.find(marker="remote-token").type("abc")

    env.user.find(marker="remote-save").click()
    await settle(env)

    await until(env, lambda: env.user.notify.contains("Remote worker saved."))
    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.remote_url, saved.remote_token) == (
        "remote",
        "http://gpu-box:41738",
        "abc",
    )
    assert "Enter the worker's URL and press Save to transcribe on the worker." not in label_texts(
        env.user
    )
    await hides(env.user, marker="model-download")


async def test_worker_edits_are_kept_and_closing_the_settings_warns_about_them(env: Env) -> None:
    await choose_remote(env)
    env.user.find(marker="remote-url").type("http://gpu-box:41738")
    env.user.find(marker="remote-token").type("abc")

    env.user.find(marker="settings-close").click()
    await settle(env)

    await until(env, lambda: env.user.notify.contains("not saved yet"))
    await open_settings(env)
    assert element_of(env.user, "remote-url", ui.input).value == "http://gpu-box:41738"
    assert element_of(env.user, "remote-token", ui.input).value == "abc"
    assert env.settings_store.load().transcription.remote_url == ""


async def test_closing_the_settings_without_worker_edits_does_not_warn(env: Env) -> None:
    await open_settings(env)
    env.user.find(marker="settings-close").click()
    await settle(env)
    await choose_remote(env)
    env.user.find(marker="remote-url").type("http://gpu-box:41738")
    env.user.find(marker="remote-save").click()
    await settle(env)

    env.user.find(marker="settings-close").click()
    await settle(env)

    assert not env.user.notify.contains("not saved yet")


async def test_choosing_this_pc_again_drops_the_unsaved_choice_of_the_worker(env: Env) -> None:
    await choose_remote(env)

    env.user.find(marker="backend").click()
    env.user.find("This PC").click()
    await settle(env)

    assert not has_marker(env.user, "remote-url")
    assert element_of(env.user, "backend", ui.select).value == "local"
    env.user.find(marker="settings-close").click()
    await settle(env)
    assert not env.user.notify.contains("not saved yet")


async def test_a_stored_remote_choice_without_a_url_cannot_be_saved_blank(env: Env) -> None:
    remote = env.controller.settings.transcription.model_copy(update={"backend": "remote"})
    env.controller._settings.save(
        env.controller.settings.model_copy(update={"transcription": remote})
    )
    await open_settings(env)

    env.user.find(marker="remote-save").click()
    await settle(env)

    assert element_of(env.user, "remote-url", ui.input).value == ""
    assert env.user.notify.contains("Enter the worker's URL")


async def test_no_download_is_announced_for_a_remote_worker(env: Env) -> None:
    await sees(env.user, marker="model-download")
    env.controller.transcription.set_remote("http://gpu-box:41738", "")

    reload_folder(env.user)
    await settle(env)

    await hides(env.user, marker="model-download")


async def test_closing_the_settings_warns_when_the_worker_was_chosen_but_not_saved(
    env: Env,
) -> None:
    await choose_remote(env)

    env.user.find(marker="settings-close").click()
    await settle(env)

    await until(env, lambda: env.user.notify.contains("not saved yet"))


async def _saved_worker(env: Env) -> None:
    env.controller.transcription.set_remote("http://gpu-box:41738", "abc")
    reload_folder(env.user)
    await open_settings(env)


async def test_a_changed_worker_url_is_warned_about_even_with_the_worker_chosen(env: Env) -> None:
    await _saved_worker(env)
    env.user.find(marker="remote-url").type("9")

    env.user.find(marker="settings-close").click()
    await settle(env)

    await until(env, lambda: env.user.notify.contains("not saved yet"))


async def test_a_worker_url_typed_back_to_the_saved_one_is_not_warned_about(env: Env) -> None:
    await _saved_worker(env)
    url = element_of(env.user, "remote-url", ui.input)
    env.user.find(marker="remote-url").type("9")
    url.set_value("http://gpu-box:41738")

    env.user.find(marker="settings-close").click()
    await settle(env)

    assert not env.user.notify.contains("not saved yet")


async def test_a_worker_url_typed_with_blanks_is_no_unsaved_edit_once_saved(env: Env) -> None:
    await choose_remote(env)
    env.user.find(marker="remote-url").type(" http://gpu-box:41738 ")
    env.user.find(marker="remote-save").click()
    await settle(env)

    env.user.find(marker="settings-close").click()
    await settle(env)

    assert not env.user.notify.contains("not saved yet")


async def test_saving_a_worker_removes_the_setup_warning_about_the_local_token(
    env_without_token: Env,
) -> None:
    user = env_without_token.user
    await sees(user, marker="setup-needed")
    await choose_remote(env_without_token)
    user.find(marker="remote-url").type("http://gpu-box:41738")

    user.find(marker="remote-save").click()
    await settle(env_without_token)

    await hides(user, marker="setup-needed")
