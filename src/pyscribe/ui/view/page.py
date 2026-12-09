"""The PyScribe window: its parts wired together, laid out, and kept up to date on a timer."""

from nicegui import run, ui

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.jobs import JobStatus
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.ports import Clipboard, Dialogs
from pyscribe.ui.theme import CSS
from pyscribe.ui.view.bulk import BulkCommands, BulkView
from pyscribe.ui.view.commands import Copying, NoteSaving, RunCommands
from pyscribe.ui.view.confirm import Confirmation
from pyscribe.ui.view.controls import RecorderControls
from pyscribe.ui.view.detail import Detail
from pyscribe.ui.view.devices import DeviceNotices, DevicesPane, device_problem
from pyscribe.ui.view.feedback import Background, Feedback
from pyscribe.ui.view.listing import Listing
from pyscribe.ui.view.run_buttons import RunButtons
from pyscribe.ui.view.run_list import RunList
from pyscribe.ui.view.selection import Selection
from pyscribe.ui.view.settings import SettingsDialog
from pyscribe.ui.view.state import Browsing
from pyscribe.ui.view.title import TitleField
from pyscribe.ui.view.window import Window

TICK_S = 0.2
LEFT_DRAWER_FROM_PX = 1100
RIGHT_DRAWER_FROM_PX = 700
"""Window widths from which a drawer sits beside the middle; below, its header icon opens it."""


class Page:
    """One window: its parts, which reach each other through the callbacks wired here."""

    def __init__(self, controller: AppController, dialogs: Dialogs, clipboard: Clipboard) -> None:
        feedback = Feedback(ui.context.client)
        background = Background(feedback)
        confirm = Confirmation(background, self.refresh_recorder)
        self.w = w = Window(
            controller, feedback, background, Browsing(), confirm, dialogs, clipboard
        )

        # The parts draw each other; these look a part up when called, once all exist.
        def redraw_list() -> None:
            _ = self.run_list.entries.refresh()

        def redraw_detail() -> None:
            _ = self.detail.render.refresh()

        async def reload() -> None:
            await self.listing.refresh()

        items: dict[str, ui.element] = {}
        self.title = TitleField(w, redraw_list)
        self.selection = Selection(w, items, self.title, lambda: self.detail.show_run(force=True))
        self.notes = NoteSaving(w, self._notes_folder_chosen)
        self.copying = Copying(w)
        self.commands = RunCommands(w, redraw_detail, reload)
        self.bulk = BulkCommands(w, self.notes, redraw_detail, reload)
        self.detail = Detail(
            w,
            self.title,
            RunButtons(w, self.commands, self.copying, self.notes, self.bulk),
            BulkView(w, self.bulk, self.selection.clear_marks),
            self.copying.copy,
        )
        self.listing = Listing(w, self.selection, redraw_list, self.detail.show_run)
        self.run_list = RunList(w, items, self.selection, self.listing)
        self.controls = RecorderControls(w, self.selection.choose, self.refresh_recorder)
        self.settings = SettingsDialog(w, redraw_detail, self.notes.choose_folder)
        self.devices = DevicesPane(w, self.refresh_recorder, self.controls.update)
        self.notices = DeviceNotices(w)
        self._recorder_key: tuple[object, ...] = ()
        self._jobs_key: tuple[object, ...] = ()

    def _notes_folder_chosen(self) -> None:
        _ = self.settings.content.refresh()
        _ = self.detail.render.refresh()  # the menus name the folder

    async def render(self) -> None:
        ui.add_css(CSS)
        w = self.w
        self.listing.show(await self.listing.read())
        listed = w.state.listed()
        if listed:
            w.state.selected = w.state.anchor = listed[0].id
            w.state.marked = [listed[0].id]
        w.state.shown = self.detail.read_selected()
        with (
            ui.left_drawer(bordered=True)
            .props(f"width=320 breakpoint={LEFT_DRAWER_FROM_PX}")
            .classes("ps-drawer") as self.left
        ):
            self.run_list.render()
        with (
            ui.right_drawer(bordered=True)
            .props(f"width=300 breakpoint={RIGHT_DRAWER_FROM_PX}")
            .classes("ps-drawer") as self.right
        ):
            self.devices.render()
        with ui.header().classes("ps-header items-center gap-2 px-3 py-2"):
            ui.button(icon="menu", on_click=self.left.toggle).props(
                'flat round dense aria-label="Show or hide the recordings"'
            ).tooltip("Recordings")
            ui.label("PyScribe").classes("text-lg font-semibold tracking-tight mr-4")
            self.controls.render()
            ui.space()
            self.settings.chip()
            ui.button(icon="tune", on_click=self.settings.open).props(
                'flat round aria-label="Settings"'
            ).mark("settings").tooltip("Settings")
            ui.button(icon="graphic_eq", on_click=self.right.toggle).props(
                'flat round dense aria-label="Show or hide the microphones and speakers"'
            ).tooltip("Microphones and speakers")
        with ui.column().classes("w-full max-w-5xl mx-auto px-6 py-5 gap-4"):
            self.title.render()
            self.detail.render()
        self.settings.render()
        w.confirm.render()
        if w.c.devices.error:
            w.feedback.notify(
                device_problem(w.c.devices.error), kind="negative", timeout=0, close_button="OK"
            )
        self._recorder_key = self.recorder_key(w.c.recording.status())
        self._jobs_key = self.jobs_key(w.c.runs.statuses())
        ui.timer(TICK_S, self.tick)

    async def refresh_recorder(self) -> None:
        """Redraw everything that shows the recorder, the recordings list included."""
        self._recorder_key = ()
        await self.tick()

    async def tick(self) -> None:
        c = self.w.c
        if c.devices.claim_look():
            await run.io_bound(c.devices.look_for)  # finds selected devices that came back
        status = c.recording.status()
        recorder_key = self.recorder_key(status)
        recorder_changed = recorder_key != self._recorder_key
        if recorder_changed:
            self._recorder_key = recorder_key
            _ = self.devices.render.refresh()
            _ = self.run_list.folder.refresh()
        self.controls.update()
        self.notices.report(status)
        self.devices.update_levels()
        self.controls.show_clock(status)
        statuses = c.runs.statuses()
        jobs_key = self.jobs_key(statuses)
        if recorder_changed or jobs_key != self._jobs_key:  # the entry shows both states
            self._jobs_key = jobs_key
            await self.listing.refresh()
        self.detail.update_progress(statuses)
        self.detail.lanes.update()
        self.run_list.update_badges(statuses)
        self.run_list.show_reading(reading=self.listing.reading > 0)

    def recorder_key(self, status: RecorderStatus) -> tuple[object, ...]:
        devices = self.w.c.devices
        return (
            status.state,
            status.devices,
            status.lost,
            status.error,
            frozenset(devices.selected),
            status.run_id,
            tuple(devices.listed),  # listed again by another window or by a look
            devices.error,
        )

    def jobs_key(self, statuses: dict[str, JobStatus]) -> tuple[object, ...]:
        states = tuple(sorted((run_id, s.state) for run_id, s in statuses.items()))
        return (states, self.w.c.guard.revision)
