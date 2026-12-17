from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from app_harness import Launch, launched, log_into
from hang_guards import WAIT_S, process_ends, received
from nicegui import app
from window_targets import SPAWN, app_with_a_window, closed_window

from pyscribe.app import Outside
from pyscribe.storage.settings import PanelLayout, SettingsStore, WindowState
from pyscribe.ui.control.layout import folded_for_space
from pyscribe.ui.control.window import FIRST_WINDOW
from pyscribe.ui.native import NativePlacing

WINDOW_FRAME_PX = 40
Event = tuple[str, dict[str, int]]
RESIZED = "resized"


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Launch]:
    with log_into(tmp_path, monkeypatch), launched(tmp_path) as started:
        yield started


def _closed_after(launch: Launch, *events: Event) -> WindowState | None:
    launch.start()
    for name, args in events:
        launch.window_event(name, args)
    launch.shut_down()
    return SettingsStore(launch.settings).load().window


def _resized(width: int, height: int) -> Event:
    return (RESIZED, {"width": width, "height": height})


def test_the_first_window_has_room_for_both_side_panels(launch: Launch) -> None:
    options = launch.start()

    assert options["window_size"] == (FIRST_WINDOW.width, FIRST_WINDOW.height)
    assert launch.maximized_starts == 0
    assert folded_for_space(FIRST_WINDOW.width - WINDOW_FRAME_PX, PanelLayout()) == frozenset()


def test_the_window_opens_at_the_size_it_was_left(launch: Launch) -> None:
    kept = _closed_after(launch, _resized(1500, 1000))

    options = launch.start()

    assert kept == WindowState(width=1500, height=1000)
    assert options["window_size"] == (1500, 1000)
    assert launch.maximized_starts == 0


def test_a_maximized_window_opens_maximized_and_restores_to_its_size(launch: Launch) -> None:
    kept = _closed_after(launch, _resized(1500, 1000), ("maximized", {}), _resized(2560, 1400))

    options = launch.start()

    assert kept == WindowState(width=1500, height=1000, maximized=True)
    assert options["window_size"] == (1500, 1000)
    assert launch.maximized_starts == 1


@pytest.mark.parametrize(
    ("events", "kept"),
    [
        ([_resized(1500, 1000), ("minimized", {}), _resized(160, 28)], (1500, 1000, False)),
        (
            [
                _resized(1500, 1000),
                ("minimized", {}),
                _resized(160, 28),
                ("restored", {}),
                _resized(1400, 950),
            ],
            (1400, 950, False),
        ),
        (
            [("maximized", {}), _resized(2560, 1400), ("restored", {}), _resized(1200, 800)],
            (1200, 800, False),
        ),
        ([_resized(1500, 1000), _resized(0, 0)], (1500, 1000, False)),
        (
            [
                ("maximized", {}),
                _resized(2560, 1400),
                ("minimized", {}),
                _resized(160, 28),
                ("maximized", {}),
                _resized(2560, 1400),
            ],
            (FIRST_WINDOW.width, FIRST_WINDOW.height, True),
        ),
    ],
)
def test_a_minimized_or_maximized_window_keeps_its_own_size(
    launch: Launch, events: list[Event], kept: tuple[int, int, bool]
) -> None:
    width, height, maximized = kept

    assert _closed_after(launch, *events) == WindowState(
        width=width, height=height, maximized=maximized
    )


@pytest.mark.parametrize("mode", ["browser", "server"])
def test_a_browser_tab_leaves_the_window_size_alone(launch: Launch, mode: str) -> None:
    launch.start("--mode", mode)
    launch.shut_down()

    assert launch.window_events == {}
    assert SettingsStore(launch.settings).load().window is None


@dataclass
class _ShownWindow:
    where: tuple[int, int, int, int] = (40, 40, 1360, 900)

    def resize(self, width: int, height: int) -> None:
        x, y, _, _ = self.where
        self.where = (x, y, width, height)

    def move(self, x: int, y: int) -> None:
        _, _, width, height = self.where
        self.where = (x, y, width, height)


def test_the_native_window_moves_and_shrinks_where_it_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _ShownWindow()
    monkeypatch.setattr(app.native, "main_window", window)

    NativePlacing().place(0, 30, 1280, 690)

    assert window.where == (0, 30, 1280, 690)


def test_only_a_window_is_fitted_to_its_screen(launch: Launch) -> None:
    launch.start()
    launch.shut_down()
    launch.start("--mode", "browser")

    [window, tab] = launch.placings
    assert isinstance(window, NativePlacing)
    assert tab is None


def test_a_maximized_start_goes_to_pywebview_through_nicegui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window_args: dict[str, object] = {}
    monkeypatch.setattr(app.native, "window_args", window_args)

    Outside().open_maximized()

    assert window_args == {"maximized": True}


def test_a_window_is_told_to_end_with_its_app_and_a_browser_tab_is_not(launch: Launch) -> None:
    launch.start()
    launch.shut_down()
    told_the_window = launch.windows_ending_with_the_app
    launch.start("--mode", "browser")

    assert told_the_window == 1
    assert launch.windows_ending_with_the_app == 1


def _func_given_to_pywebview(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    start_args: dict[str, object] = {}
    monkeypatch.setattr(app.native, "start_args", start_args)
    Outside().end_window_with_app()
    func = start_args.pop("func")
    assert start_args == {}
    assert callable(func)
    return cast("Callable[[], None]", func)


def test_a_window_ends_once_its_app_is_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    func = _func_given_to_pywebview(monkeypatch)
    answers, up = SPAWN.Pipe(duplex=False)
    started = SPAWN.Process(target=app_with_a_window, args=(func, up))
    started.start()
    try:
        window_pid: int = received(answers)
    finally:
        started.kill()  # like Task Manager or a crash: the app gets no chance to clean up
        started.join(WAIT_S)
        assert not started.is_alive()

    assert process_ends(window_pid)  # otherwise it would hold the log file open for good


def test_a_closed_window_ends_while_its_app_runs_on(monkeypatch: pytest.MonkeyPatch) -> None:
    func = _func_given_to_pywebview(monkeypatch)
    closed = SPAWN.Process(target=closed_window, args=(func,), daemon=True)
    closed.start()
    try:
        closed.join(WAIT_S)
        assert not closed.is_alive()
    finally:
        closed.kill()  # one that waited for this process would hold pytest's exit for good

    assert closed.exitcode == 0
