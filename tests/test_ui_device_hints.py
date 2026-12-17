from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_harness import Env, echo_play, has_marker, page_env, sees, settle

from pyscribe.domain.devices import DeviceKind
from pyscribe.ui.view.devices import no_devices


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_no_devices_found_says_what_to_check(env: Env) -> None:
    env.backend.devices.clear()

    env.user.find(marker="refresh-devices").click()
    await settle(env)

    await sees(env.user, no_devices(DeviceKind.INPUT))
    await sees(env.user, no_devices(DeviceKind.OUTPUT))


@pytest.mark.parametrize(
    ("platform", "kind", "says"),
    [
        (
            "darwin",
            DeviceKind.INPUT,
            "Allow microphone access under Privacy & Security, Microphone.",
        ),
        ("darwin", DeviceKind.OUTPUT, "Privacy & Security, Screen & System Audio Recording."),
        ("win32", DeviceKind.INPUT, "Settings, Privacy & security, Microphone."),
        ("win32", DeviceKind.OUTPUT, "connected."),
        ("linux", DeviceKind.INPUT, "connected."),
        ("linux", DeviceKind.OUTPUT, "connected."),
    ],
)
def test_the_hint_without_devices_names_only_the_setting_that_lets_them_in(
    platform: str, kind: DeviceKind, says: str
) -> None:
    hint = no_devices(kind, platform)

    assert hint.endswith(says)
    assert ("macOS" not in hint, hint.count("Allow")) == (True, says != "connected.")


async def test_no_speakers_found_is_not_blamed_on_the_microphone_setting(env: Env) -> None:
    env.backend.devices[:] = [d for d in env.backend.devices if d.kind is DeviceKind.INPUT]

    env.user.find(marker="refresh-devices").click()
    await settle(env)

    await sees(env.user, marker=f"no-devices:{DeviceKind.OUTPUT}")
    [hint] = env.user.find(marker=f"no-devices:{DeviceKind.OUTPUT}").elements
    assert isinstance(hint, ui.label)
    assert hint.text == no_devices(DeviceKind.OUTPUT)
    assert not has_marker(env.user, f"no-devices:{DeviceKind.INPUT}")
