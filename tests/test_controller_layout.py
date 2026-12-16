import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import rebuilt, running_controller
from fakes import FakeClock

from pyscribe.storage.settings import PanelLayout, PanelState, SettingsStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.layout import PANEL_NARROWEST, PANEL_WIDEST


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def test_both_panels_start_open_at_their_widths(controller: AppController) -> None:
    assert controller.layout.current == PanelLayout(
        recordings=PanelState(width=288, open=True), recorder=PanelState(width=272, open=True)
    )


def test_a_panel_keeps_the_width_it_was_given_within_its_limits(
    controller: AppController,
) -> None:
    layout = controller.layout

    layout.set_width("recordings", 300.6)
    layout.set_width("recorder", 9999)
    assert (layout.panel("recordings").width, layout.panel("recorder").width) == (301, PANEL_WIDEST)
    layout.set_width("recorder", 3)
    assert layout.panel("recorder").width == PANEL_NARROWEST
    assert layout.panel("recordings").width == 301

    assert rebuilt(controller._s).layout.current == layout.current


def test_a_width_changes_its_own_panel_alone(controller: AppController) -> None:
    layout = controller.layout
    layout.set_open("recorder", is_open=False)

    layout.set_width("recorder", 330)

    assert layout.panel("recorder") == PanelState(width=330, open=False)
    assert layout.panel("recordings") == PanelState(width=288, open=True)


def test_a_closed_panel_stays_closed_after_a_restart(controller: AppController) -> None:
    controller.layout.set_open("recorder", is_open=False)

    again = rebuilt(controller._s).layout
    assert (again.panel("recordings").open, again.panel("recorder").open) == (True, False)


def test_a_stored_width_out_of_its_limits_is_shown_within_them(controller: AppController) -> None:
    store = controller._s.settings_store
    assert isinstance(store, SettingsStore)
    data = json.loads(store.path.read_text(encoding="utf-8"))
    data["layout"] = {"recordings": {"width": 5000}, "recorder": {"width": -20, "open": False}}
    store.path.write_text(json.dumps(data), encoding="utf-8")

    shown = rebuilt(controller._s).layout
    assert (shown.panel("recordings").width, shown.panel("recorder").width) == (
        PANEL_WIDEST,
        PANEL_NARROWEST,
    )
    assert not shown.panel("recorder").open
