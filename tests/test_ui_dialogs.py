"""The browser-mode path dialogs and the native-window ports, without a window or a browser."""

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import webview
from nicegui import app, ui
from nicegui.testing.user_simulation import user_simulation

from pyscribe.ui import native
from pyscribe.ui.dialogs import TypedPathDialogs
from pyscribe.ui.native import BrowserClipboard, NativeDialogs
from pyscribe.ui.ports import AUDIO_FILE_TYPES

START = Path("start") / "folder"


@pytest.mark.parametrize("ask", ["folder", "audio"])
async def test_the_typed_path_is_returned(ask: str) -> None:
    answers: list[Path | None] = []

    def page() -> None:
        async def pick_folder() -> None:
            answers.append(await TypedPathDialogs().pick_folder(START))

        async def pick_audio() -> None:
            answers.append(await TypedPathDialogs().pick_audio_file())

        ui.button("Folder", on_click=pick_folder).mark("folder")
        ui.button("Audio", on_click=pick_audio).mark("audio")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker=ask).click()
        await user.should_see(marker="path-input")
        [field] = user.find(marker="path-input").elements
        assert isinstance(field, ui.input)
        assert field.value == (str(START) if ask == "folder" else "")
        field.value = "typed path"
        user.find(marker="path-ok").click()
        await user.should_not_see(marker="path-input")

    assert answers == [Path("typed path")]


async def test_the_dialog_names_what_is_asked_for() -> None:
    def page() -> None:
        async def pick() -> None:
            await TypedPathDialogs().pick_audio_file()

        ui.button("Audio", on_click=pick).mark("audio")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker="audio").click()

        await user.should_see("Audio or video file to import")


@pytest.mark.parametrize("typed", ["", "   "])
async def test_a_blank_path_counts_as_no_answer(typed: str) -> None:
    answers: list[Path | None] = [Path("sentinel")]

    def page() -> None:
        async def pick() -> None:
            answers[:] = [await TypedPathDialogs().pick_audio_file()]

        ui.button("Audio", on_click=pick).mark("audio")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker="audio").click()
        await user.should_see(marker="path-input")
        [field] = user.find(marker="path-input").elements
        assert isinstance(field, ui.input)
        field.value = typed
        user.find(marker="path-ok").click()
        await user.should_not_see(marker="path-input")

    assert answers == [None]


async def test_cancelling_the_dialog_gives_no_path() -> None:
    answers: list[Path | None] = [Path("sentinel")]

    def page() -> None:
        async def pick() -> None:
            answers[:] = [await TypedPathDialogs().pick_folder(START)]

        ui.button("Folder", on_click=pick).mark("folder")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker="folder").click()
        await user.should_see(marker="path-input")
        user.find("Cancel").click()
        await user.should_not_see(marker="path-input")

    assert answers == [None]


@dataclass
class FakeWindow:
    """Stands in for the pywebview window: returns what the user would have picked."""

    chosen: tuple[str, ...] | None
    calls: list[tuple[object, dict[str, object]]] = field(default_factory=list)

    async def create_file_dialog(
        self, dialog_type: object, **options: object
    ) -> tuple[str, ...] | None:
        self.calls.append((dialog_type, options))
        return self.chosen


def _open_window(monkeypatch: pytest.MonkeyPatch, chosen: tuple[str, ...] | None) -> FakeWindow:
    window = FakeWindow(chosen)
    monkeypatch.setattr(app.native, "main_window", window)
    return window


async def test_the_native_folder_dialog_starts_in_the_current_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _open_window(monkeypatch, ("picked",))

    folder = await NativeDialogs().pick_folder(START)

    assert folder == Path("picked")
    assert window.calls == [(webview.FileDialog.FOLDER, {"directory": str(START)})]


async def test_the_native_file_dialog_offers_audio_and_video_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _open_window(monkeypatch, ("a.flac",))

    source = await NativeDialogs().pick_audio_file()

    assert source == Path("a.flac")
    assert window.calls == [(webview.FileDialog.OPEN, {"file_types": AUDIO_FILE_TYPES})]


async def test_closing_a_native_dialog_gives_no_path(monkeypatch: pytest.MonkeyPatch) -> None:
    _open_window(monkeypatch, None)

    assert await NativeDialogs().pick_folder(START) is None
    assert await NativeDialogs().pick_audio_file() is None


async def test_native_dialogs_explain_when_there_is_no_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app.native, "main_window", None)

    with pytest.raises(RuntimeError, match="native window is not open"):
        await NativeDialogs().pick_folder(START)


def test_the_clipboard_writes_through_the_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[str] = []
    monkeypatch.setattr(
        native, "ui", SimpleNamespace(clipboard=SimpleNamespace(write=written.append))
    )

    BrowserClipboard().copy("Hallo")

    assert written == ["Hallo"]
