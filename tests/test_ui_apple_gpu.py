from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_checks import choose_remote, open_settings
from ui_harness import Env, Machine, echo_play, element_of, has_marker, page_env, sees, settle

from pyscribe.ui.control.transcription import AppleGpu


@pytest.fixture
async def mac(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, machine=Machine(apple_silicon=True)):
        yield e


@pytest.fixture
async def other(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_a_mac_offers_its_gpu_turned_on(mac: Env) -> None:
    await open_settings(mac)

    assert element_of(mac.user, "apple-gpu", ui.switch).value is True


async def test_turning_the_apple_gpu_off_is_saved(mac: Env) -> None:
    await open_settings(mac)

    mac.user.find(marker="apple-gpu").click()
    await settle(mac)

    assert mac.settings_store.load().transcription.apple_gpu is False


async def test_a_gpu_pyscribe_turned_off_says_why(mac: Env) -> None:
    AppleGpu(mac.controller._settings).failed("RuntimeError: Metal ran out of memory")

    await open_settings(mac)

    assert element_of(mac.user, "apple-gpu", ui.switch).value is False
    await sees(mac.user, "RuntimeError: Metal ran out of memory")


async def test_other_computers_have_no_apple_gpu_to_offer(other: Env) -> None:
    await open_settings(other)

    assert not has_marker(other.user, "apple-gpu")


async def test_a_mac_transcribing_on_a_worker_offers_no_apple_gpu(mac: Env) -> None:
    await choose_remote(mac)

    assert not has_marker(mac.user, "apple-gpu")


async def test_a_gpu_that_is_on_shows_no_reason_for_turning_it_off(mac: Env) -> None:
    keeper = mac.controller._settings  # a settings file edited by hand: on, with a reason
    keeper.update(
        transcription=keeper.current.transcription.model_copy(
            update={"apple_gpu_off_because": "an old failure"}
        )
    )

    await open_settings(mac)

    assert element_of(mac.user, "apple-gpu", ui.switch).value is True
    assert not has_marker(mac.user, "apple-gpu-off")
