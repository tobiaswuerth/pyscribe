from nicegui import run, ui

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.ports import Clipboard, Dialogs, WindowPlacing
from pyscribe.ui.theme import CSS, NEGATIVE, POSITIVE, PRIMARY
from pyscribe.ui.view.bulk import BulkCommands, BulkView
from pyscribe.ui.view.commands import Copying, NoteSaving, RunCommands
from pyscribe.ui.view.confirm import Confirmation
from pyscribe.ui.view.controls import RecorderControls
from pyscribe.ui.view.detail import Detail
from pyscribe.ui.view.devices import DeviceNotices, DevicesPane, device_problem
from pyscribe.ui.view.feedback import Background, Feedback
from pyscribe.ui.view.listing import Listing
from pyscribe.ui.view.main_area import MainArea
from pyscribe.ui.view.panels import Panels
from pyscribe.ui.view.recorder_panel import RecorderPanel
from pyscribe.ui.view.run_list import RunList
from pyscribe.ui.view.run_menu import RunMenu
from pyscribe.ui.view.screen import SCREEN_EVENT, fit_to_screen
from pyscribe.ui.view.selection import Selection
from pyscribe.ui.view.settings import SettingsView
from pyscribe.ui.view.state import Browsing
from pyscribe.ui.view.step_actions import StepActions
from pyscribe.ui.view.title import TitleField
from pyscribe.ui.view.user_notes import RunFields, UserNotesField
from pyscribe.ui.view.wave_script import WAVE_SCRIPT
from pyscribe.ui.view.window import Window

TICK_S = 0.2
FOCUS_EVENT = "pyscribe-focus"
RESIZE_EVENT = "pyscribe-resize"
_DETAIL = "(e) => emit(e.detail)"
_WINDOW_SCRIPT = f"""<script>
window.addEventListener('focus', () => document.querySelector('.nicegui-content')
  .dispatchEvent(new Event('{FOCUS_EVENT}')));
(() => {{
  let width = 0;
  const watch = () => {{
    const content = document.querySelector('.nicegui-content');
    if (!content) return requestAnimationFrame(watch);
    content.dispatchEvent(new CustomEvent('{SCREEN_EVENT}', {{detail: {{x: screen.availLeft,
      y: screen.availTop, width: screen.availWidth, height: screen.availHeight}}}}));
    new ResizeObserver(() => {{
      if (window.innerWidth === width) return;
      width = window.innerWidth;
      content.dispatchEvent(new CustomEvent('{RESIZE_EVENT}', {{detail: width}}));
    }}).observe(content);
  }};
  watch();
}})();
</script>"""


class Page:
    def __init__(
        self,
        controller: AppController,
        dialogs: Dialogs,
        clipboard: Clipboard,
        placing: WindowPlacing | None = None,
    ) -> None:
        feedback = Feedback(ui.context.client)
        background = Background(feedback)
        confirm = Confirmation(background, self.refresh_recorder)
        self.w = w = Window(
            controller, feedback, background, Browsing(), confirm, dialogs, clipboard, placing
        )

        # The parts draw each other; these look a part up when called, once all exist.
        def redraw_list() -> None:
            _ = self.run_list.entries.refresh()
            _ = self.run_list.archived.refresh()

        def redraw_detail() -> None:
            self.detail.redraw()

        def redraw_both() -> None:  # the list shows a summary being written too
            redraw_detail()
            redraw_list()

        async def reload() -> None:
            await self.listing.refresh()

        def close_settings() -> None:
            self.main.close_settings()

        def show_settings_row() -> None:
            _ = self.recorder.settings_row.refresh()

        def settings_changed() -> None:
            redraw_detail()
            show_settings_row()  # a change can make speakers ready, or need setting up

        items: dict[str, ui.element] = {}
        fields = RunFields(TitleField(w, redraw_list), UserNotesField(w))
        self.selection = Selection(w, items, fields, self.picked)
        self.notes = NoteSaving(w, self._notes_folder_chosen)
        self.copying = Copying(w)
        self.commands = RunCommands(w, redraw_both, reload)
        self.bulk = BulkCommands(w, self.notes, redraw_both, reload)
        run_menu = RunMenu(w, self.bulk)
        self.detail = Detail(
            w,
            fields,
            StepActions(w, self.commands, self.copying, self.notes),
            BulkView(w, self.bulk, self.selection.clear_marks),
            run_menu,
        )
        self.listing = Listing(w, self.selection, redraw_list, self.detail.show_run)
        self.run_list = RunList(w, items, self.selection, self.listing, run_menu)
        self.controls = RecorderControls(w, self.selection.choose, self.refresh_recorder)
        self.settings = SettingsView(
            w, settings_changed, self.notes.choose_folder, close_settings, reload
        )
        self.devices = DevicesPane(w, self.refresh_recorder, self.controls.update)
        self.notices = DeviceNotices(w)
        self.panels = Panels(w)
        self.main = MainArea(self.detail, self.settings, show_settings_row)
        self.recorder = RecorderPanel(
            w, self.controls, self.devices, self.main, self.panels.toggle("recorder")
        )
        self._recorder_key: tuple[object, ...] = ()
        self._jobs_key: tuple[object, ...] = ()

    def _notes_folder_chosen(self) -> None:
        _ = self.settings.content.refresh()
        self.detail.redraw()  # the menus name the folder

    def picked(self) -> None:
        self.main.close_settings()
        self.detail.show_run(force=True)

    async def render(self) -> None:
        ui.add_css(CSS)
        ui.colors(primary=PRIMARY, negative=NEGATIVE, positive=POSITIVE)
        ui.add_body_html(_WINDOW_SCRIPT)
        ui.add_body_html(WAVE_SCRIPT)
        window = ui.context.client.content.classes("ps-root").mark("window")
        window.on(FOCUS_EVENT, self.listing.refresh)  # another program may have changed the folder
        window.on(
            RESIZE_EVENT,
            lambda e: self.panels.fit(float(e.args)),
            js_handler=_DETAIL,
            throttle=0.1,
        )
        window.on(SCREEN_EVENT, lambda e: fit_to_screen(self.w, e.args), js_handler=_DETAIL)
        w = self.w
        w.c.microphones.ask_if_never_asked()
        self.listing.show(await self.listing.read())
        listed = w.state.listed()
        if listed:
            w.state.selected = w.state.anchor = listed[0].id
            w.state.marked = [listed[0].id]
        w.state.shown = self.detail.read_selected()
        outer = self.panels.splitter("recordings", reverse=False)
        with outer.before:
            with ui.element("div").classes("ps-panel w-full") as runs:
                self.run_list.render(self.panels.toggle("recordings"))
            with ui.element("div").classes("ps-panel w-full") as runs_rail:
                self.run_list.rail(self.panels.toggle("recordings"))
        self.panels.add("recordings", outer, runs, runs_rail)
        with outer.after:
            inner = self.panels.splitter("recorder", reverse=True)
            with inner.before:
                self.main.render()
            with inner.after:
                with ui.element("div").classes("ps-panel w-full") as recording:
                    self.recorder.render()
                with ui.element("div").classes("ps-panel w-full") as recording_rail:
                    self.recorder.rail()
            self.panels.add("recorder", inner, recording, recording_rail)
        w.confirm.render()
        if w.c.devices.error:
            w.feedback.notify(
                device_problem(w.c.devices.error), kind="negative", timeout=0, close_button="OK"
            )
        self._recorder_key = self.recorder_key(w.c.recording.status())
        self._jobs_key = self.jobs_key(w.c.runs.statuses())
        ui.timer(TICK_S, self.tick)

    async def refresh_recorder(self) -> None:
        self._recorder_key = ()
        await self.tick()

    async def tick(self) -> None:
        c = self.w.c
        self.recorder.updates.check()
        if c.devices.claim_look():
            await run.io_bound(c.devices.look_for)  # finds selected devices that came back
        status = c.recording.status()
        recorder_key = self.recorder_key(status)
        recorder_changed = recorder_key != self._recorder_key
        if recorder_changed:
            self._recorder_key = recorder_key
            _ = self.devices.render.refresh()
            if self.main.settings_open:  # the folder can change only while nothing records
                _ = self.settings.content.refresh()
        self.controls.update()
        self.notices.report(status)
        self.devices.show_access()
        self.devices.update_levels()
        self.controls.show_status(status)
        self.listing.show_automatic(c.automatic.summarizing)
        statuses = c.runs.statuses()
        jobs_key = self.jobs_key(statuses)
        if recorder_changed or jobs_key != self._jobs_key:  # the entry shows both states
            self._jobs_key = jobs_key
            await self.listing.refresh()
            _ = self.recorder.settings_row.refresh()
        self.detail.run.update_progress(statuses)
        self.detail.run.update_recording(status.elapsed_s)
        self.detail.run.lanes.update()
        self.run_list.update_figures(statuses, format_duration(status.elapsed_s))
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
        return (states, self.w.c.guard.revision, self.w.state.automatic)
