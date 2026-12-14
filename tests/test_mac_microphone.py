import sys
from collections.abc import Callable
from types import ModuleType, SimpleNamespace

import pytest
from fake_audio_libs import library

from pyscribe.audio.macos_permission import PRIVACY_SETTINGS, SOME_APP, MacMicrophonePermission
from pyscribe.audio.permission import Access, default_microphone_permission

AUDIO = "soun"
NOT_ALLOWED = False


def _foundation(status: int, asked: list[Callable[[bool], None]] | None = None) -> ModuleType:
    def status_of(media_type: str) -> int:
        assert media_type == AUDIO
        return status

    def request(media_type: str, handler: Callable[[bool], None]) -> None:
        assert media_type == AUDIO
        (asked if asked is not None else []).append(handler)

    device = SimpleNamespace(
        authorizationStatusForMediaType_=status_of,
        requestAccessForMediaType_completionHandler_=request,
    )
    return library("AVFoundation", AVCaptureDevice=device, AVMediaTypeAudio=AUDIO)


@pytest.mark.parametrize(
    ("status", "access"),
    [(0, Access.NOT_ASKED), (1, Access.DENIED), (2, Access.DENIED), (3, Access.GRANTED)],
)
def test_the_answer_macos_keeps_is_read(status: int, access: Access) -> None:
    permission = MacMicrophonePermission(foundation=_foundation(status), environ={})
    assert permission.access() is access


def test_asking_shows_the_prompt_and_logs_the_answer(caplog: pytest.LogCaptureFixture) -> None:
    asked: list[Callable[[bool], None]] = []
    MacMicrophonePermission(foundation=_foundation(0, asked), environ={}).ask()
    (answered,) = asked

    with caplog.at_level("INFO"):
        answered(NOT_ALLOWED)
    assert "not allowed" in caplog.text


@pytest.mark.parametrize(
    ("program", "app"),
    [("Apple_Terminal", "Terminal"), ("vscode", "Visual Studio Code"), ("other", SOME_APP)],
)
def test_the_app_to_allow_is_the_terminal_pyscribe_runs_in(program: str, app: str) -> None:
    permission = MacMicrophonePermission(
        foundation=_foundation(0), environ={"TERM_PROGRAM": program}
    )
    assert permission.app == app
    assert permission.settings_page == PRIVACY_SETTINGS


def test_only_a_mac_asks_for_permission(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "AVFoundation", _foundation(3))
    assert default_microphone_permission("win32") is None
    assert default_microphone_permission("linux") is None
    mac = default_microphone_permission("darwin")
    assert mac is not None
    assert mac.access() is Access.GRANTED
