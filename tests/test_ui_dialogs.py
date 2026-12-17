import asyncio
from collections.abc import Awaitable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import webview
from nicegui import app, ui
from nicegui.testing.user_simulation import user_simulation
from ui_harness import hides, sees

from pyscribe.ui.dialogs import TypedPathDialogs, typed_path
from pyscribe.ui.native import BrowserClipboard, NativeDialogs
from pyscribe.ui.ports import AUDIO_FILE_TYPES

START = Path("start") / "folder"


@pytest.mark.parametrize("ask", ["folder", "audio"])
async def test_the_typed_path_is_returned(ask: str) -> None:
    answers: list[Path | None] = []

    def page() -> None:
        async def pick_folder() -> None:
            answers.append(await TypedPathDialogs().pick_folder(START, "Folder for recordings"))

        async def pick_audio() -> None:
            answers.append(await TypedPathDialogs().pick_audio_file())

        ui.button("Folder", on_click=pick_folder).mark("folder")
        ui.button("Audio", on_click=pick_audio).mark("audio")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker=ask).click()
        await sees(user, marker="path-input")
        [field] = user.find(marker="path-input").elements
        assert isinstance(field, ui.input)
        assert field.value == (str(START) if ask == "folder" else "")
        field.value = "typed path"
        user.find(marker="path-ok").click()
        await hides(user, marker="path-input")

    assert answers == [Path("typed path")]


@pytest.mark.parametrize(
    ("ask", "title"),
    [("audio", "Audio or video file to import"), ("folder", "Folder for notes")],
)
async def test_the_dialog_names_what_is_asked_for_and_is_ready_for_typing(
    ask: str, title: str
) -> None:
    def page() -> None:
        async def pick_audio() -> None:
            await TypedPathDialogs().pick_audio_file()

        async def pick_folder() -> None:
            await TypedPathDialogs().pick_folder(START, "Folder for notes")

        ui.button("Audio", on_click=pick_audio).mark("audio")
        ui.button("Folder", on_click=pick_folder).mark("folder")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker=ask).click()

        await sees(user, title)
        [field] = user.find(marker="path-input").elements
        assert "autofocus" in field.props
        [ok] = user.find(marker="path-ok").elements
        cancel = user.find(content="Cancel").elements.pop()
        assert "no-caps" in ok.props
        assert "no-caps" in cancel.props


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
        await sees(user, marker="path-input")
        [field] = user.find(marker="path-input").elements
        assert isinstance(field, ui.input)
        field.value = typed
        user.find(marker="path-ok").click()
        await hides(user, marker="path-input")

    assert answers == [None]


async def test_cancelling_the_dialog_gives_no_path() -> None:
    answers: list[Path | None] = [Path("sentinel")]

    def page() -> None:
        async def pick() -> None:
            answers[:] = [await TypedPathDialogs().pick_folder(START, "Folder for recordings")]

        ui.button("Folder", on_click=pick).mark("folder")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker="folder").click()
        await sees(user, marker="path-input")
        user.find("Cancel").click()
        await hides(user, marker="path-input")

    assert answers == [None]


@dataclass
class FakeWindow:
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

    folder = await NativeDialogs().pick_folder(START, "Folder for recordings")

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

    assert await NativeDialogs().pick_folder(START, "Folder for recordings") is None
    assert await NativeDialogs().pick_audio_file() is None


async def test_native_dialogs_explain_when_there_is_no_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app.native, "main_window", None)

    with pytest.raises(RuntimeError, match="native window is not open"):
        await NativeDialogs().pick_folder(START, "Folder for recordings")


@pytest.mark.parametrize("answer", [True, False, None])
async def test_the_clipboard_reports_what_the_browser_answered(*, answer: bool | None) -> None:
    scripts: list[str] = []

    async def answered() -> bool | None:
        return answer

    def run_javascript(code: str, *, timeout: float) -> Awaitable[bool | None]:
        assert timeout >= 1
        scripts.append(code)
        return answered()

    copied = await BrowserClipboard(run_javascript=run_javascript).copy('Hallo "Welt"\n')

    assert copied is (answer is True)
    assert 'writeText("Hallo \\"Welt\\"\\n")' in scripts[0]


async def test_a_page_that_does_not_answer_is_a_clipboard_that_could_not_copy() -> None:
    async def silent() -> bool | None:
        raise TimeoutError

    def run_javascript(code: str, *, timeout: float) -> Awaitable[bool | None]:
        del code, timeout
        return silent()

    assert await BrowserClipboard(run_javascript=run_javascript).copy("Hallo") is False


@pytest.mark.parametrize(
    ("typed", "path"),
    [
        ("typed path", Path("typed path")),
        ('  "C:/Users/Me/Meeting notes.flac"  ', Path("C:/Users/Me/Meeting notes.flac")),
        ("'/home/me/talk.flac'", Path("/home/me/talk.flac")),
        ('" spaced "', Path("spaced")),
        ("~/talks", Path.home() / "talks"),
        ('"~/talks"', Path.home() / "talks"),
        ('"unbalanced', Path('"unbalanced')),
        ('"', Path('"')),
        ("'mixed\"", Path("'mixed\"")),
    ],
)
def test_a_typed_or_pasted_path_loses_its_quotes_and_expands_the_home_folder(
    typed: str, path: Path
) -> None:
    assert typed_path(typed) == path


@pytest.mark.parametrize("nothing", ["", "   ", '""', "''", None])
def test_no_path_typed_is_no_answer(nothing: str | None) -> None:
    assert typed_path(nothing) is None


async def test_a_quoted_path_typed_into_the_dialog_is_cleaned() -> None:
    answers: list[Path | None] = []

    def page() -> None:
        async def pick() -> None:
            answers.append(await TypedPathDialogs().pick_audio_file())

        ui.button("Audio", on_click=pick).mark("audio")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker="audio").click()
        await sees(user, marker="path-input")
        user.find(marker="path-input").type('"~/Meeting notes.flac"')
        user.find(marker="path-ok").click()
        await hides(user, marker="path-input")

    assert answers == [Path.home() / "Meeting notes.flac"]


async def test_enter_in_the_path_field_submits_it() -> None:
    answers: list[Path | None] = []

    def page() -> None:
        async def pick() -> None:
            answers.append(await TypedPathDialogs().pick_folder(START, "Folder for recordings"))

        ui.button("Folder", on_click=pick).mark("folder")

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker="folder").click()
        await sees(user, marker="path-input")
        user.find(marker="path-input").clear().type("elsewhere").trigger("keydown.enter")
        await hides(user, marker="path-input")

    assert answers == [Path("elsewhere")]


async def test_the_dialog_and_the_typed_path_survive_a_refresh_of_the_area_it_was_opened_from() -> (
    None
):
    answers: list[Path | None] = []
    areas: list[ui.refreshable[[], None]] = []

    def page() -> None:
        async def pick() -> None:
            answers.append(await TypedPathDialogs().pick_audio_file())

        @ui.refreshable
        def area() -> None:
            ui.button("Audio", on_click=pick).mark("audio")

        area()
        areas.append(area)

    async with user_simulation(page) as user:
        await user.open("/")
        user.find(marker="audio").click()
        await sees(user, marker="path-input")
        [field] = user.find(marker="path-input").elements
        assert isinstance(field, ui.input)
        field.value = "typed path"

        _ = areas[0].refresh()  # e.g. a device came and went, and the page redrew the button's area
        for _ in range(10):
            await asyncio.sleep(0)

        [same] = user.find(marker="path-input").elements
        assert same is field
        assert field.value == "typed path"
        user.find(marker="path-ok").click()
        await hides(user, marker="path-input")

    assert answers == [Path("typed path")]


def test_the_file_dialog_offers_every_common_audio_and_video_type() -> None:
    offered = AUDIO_FILE_TYPES[0].split("(")[1].removesuffix(")").split(";")

    for suffix in ("wav", "mp3", "m4a", "aiff", "aif", "avi", "m4v", "wmv", "mpg", "mkv"):
        assert f"*.{suffix}" in offered
