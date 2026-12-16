from collections.abc import Awaitable, Callable
from functools import partial

from nicegui import run, ui

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.ui.view.describe import device_marker
from pyscribe.ui.view.elements import icon_button, operable, text_button
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.window import Window

LOST_HELP = (
    "This device stopped delivering audio (unplugged, disabled, or reset by a call app). "
    "PyScribe opens it again every few seconds and continues its track once audio arrives; "
    "until then the track records silence, so everything stays aligned."
)
NO_DEVICES = (
    "No devices found. Check that the device is connected; on macOS allow PyScribe under "
    "Privacy & Security, Microphone and System Audio Recording."
)


def _lost(device_id: str, status: RecorderStatus) -> bool:
    return device_id in status.lost and device_id in status.devices


def _row_classes(device_id: str, status: RecorderStatus, *, chosen: bool) -> str:
    lost = _lost(device_id, status)
    return "ps-device" + (" selected" if chosen else "") + (" lost" if lost else "")


def device_problem(error: str | None) -> str:
    return f"The audio devices could not be listed: {error}"


class DevicesPane:
    def __init__(
        self,
        w: Window,
        after: Callable[[], Awaitable[None]],
        controls_changed: Callable[[], None],
    ) -> None:
        self._w = w
        self._after = after
        self._controls_changed = controls_changed
        self.levels: dict[str, ui.linear_progress] = {}
        self.rows: dict[str, ui.element] = {}
        self._missing_hidden: tuple[str, ...] = ()
        self.denied = False

    @ui.refreshable_method
    def render(self) -> None:
        devices = self._w.c.devices
        status = self._w.c.recording.status()
        self.levels.clear()
        self.rows.clear()
        self.denied = self._w.c.microphones.denied()
        if self.denied:
            self.microphones_denied()
        if devices.error:
            ui.label(device_problem(devices.error)).classes("text-sm ps-error").mark("device-error")
        missing = tuple(devices.missing())
        if missing != self._missing_hidden:
            self._missing_hidden = ()
        if missing and not self._missing_hidden:
            with ui.row().classes("items-center w-full no-wrap gap-1"):
                ui.label("Selected but not connected: " + ", ".join(missing)).classes(
                    "text-sm ps-muted flex-1 min-w-0"
                ).mark("missing-devices")
                icon_button(
                    "close",
                    "Hide this hint; it shows again when another device goes missing",
                    partial(self.hide_missing, missing),
                ).mark("hide-missing-devices")
        for kind, title, icon in (
            (DeviceKind.INPUT, "Microphones", "mic"),
            (DeviceKind.OUTPUT, "System audio", "volume_up"),
        ):
            with ui.row().classes("items-center w-full no-wrap px-1.5 pt-2 pb-1.5 min-h-[34px]"):
                ui.label(title).classes("ps-label")
                ui.space()
                if kind is DeviceKind.INPUT:
                    icon_button("refresh", "Look for new devices", self.refresh).mark(
                        "refresh-devices"
                    )
            listed = devices.of_kind(kind)
            with ui.column().classes("w-full gap-0"):
                if not listed:
                    ui.label(NO_DEVICES).classes("text-sm ps-muted")
                for device in listed:
                    self.row(device, status, icon)

    def microphones_denied(self) -> None:
        app = self._w.c.microphones.app
        with ui.column().classes("ps-notice w-full gap-2").mark("microphone-denied"):
            ui.label(
                f"macOS does not let {app} use the microphones, so they record silence. Turn "
                f"{app} on under Microphone, then quit it and start PyScribe again."
            ).classes("text-sm")
            text_button("Open microphone settings", self.open_microphone_settings).mark(
                "microphone-settings"
            )

    def open_microphone_settings(self) -> None:
        page = self._w.c.microphones.settings_page
        self._w.feedback.guard(lambda: self._w.dialogs.open_page(page))

    def show_access(self) -> None:
        if self._w.c.microphones.denied() != self.denied:
            _ = self.render.refresh()

    def hide_missing(self, missing: tuple[str, ...]) -> None:
        self._missing_hidden = missing
        _ = self.render.refresh()

    def row(self, device: AudioDevice, status: RecorderStatus, icon: str) -> None:
        devices = self._w.c.devices
        chosen = device.id in devices.selected
        row = ui.element("div").classes(_row_classes(device.id, status, chosen=chosen))
        row.mark(device_marker(device.id))
        operable(row, partial(self.toggle, device.id), role="checkbox")
        row.props(f"aria-checked={str(chosen).lower()}")
        self.rows[device.id] = row
        with row:
            with ui.row().classes("items-center no-wrap gap-2.5 w-full"):
                with ui.element("span").classes("ps-check"):
                    if chosen:
                        ui.icon("check")
                ui.icon(icon).classes("ps-muted text-sm")
                name = ui.label(device.name).classes("flex-1 ellipsis min-w-0 font-medium")
                name.props["title"] = device.name
                if _lost(device.id, status):
                    ui.label("Disconnected").classes("text-xs font-semibold ps-error").tooltip(
                        LOST_HELP
                    )
            self.levels[device.id] = (
                ui.linear_progress(
                    value=devices.levels().get(device.id, 0.0),
                    show_value=False,
                    size="3px",
                    color="primary" if chosen else "grey-7",
                )
                .props("instant-feedback rounded")
                .classes("mt-2 ml-6 w-auto")
                .mark("level-" + device_marker(device.id))
            )
            problem = devices.problems().get(device.id)
            if problem:
                ui.label(f"No level: {problem}").classes("text-xs ps-error ellipsis ml-6").tooltip(
                    problem
                )

    def update_levels(self) -> None:
        levels = self._w.c.devices.levels()
        for device_id, bar in self.levels.items():
            bar.set_value(levels.get(device_id, 0.0))

    async def toggle(self, device_id: str) -> None:
        c = self._w.c
        if device_id in c.devices.selected and device_id in c.recording.status().devices:
            name = next((d.name for d in c.devices.listed if d.id == device_id), device_id)
            self._w.confirm.ask(
                f"Stop recording '{name}'? Its track ends here; ticking it again starts a new one.",
                lambda: c.devices.toggle(device_id),
                label="Remove",
            )
            return
        await self._w.background.offload(lambda: c.devices.toggle(device_id))
        await self._after()
        row = self.rows.get(device_id)
        if row is not None:  # the rows were rebuilt; keep the keyboard where it was
            _ = row.run_method("focus")

    async def refresh(self) -> None:
        c, feedback = self._w.c, self._w.feedback
        if c.recording.status().state is not RecorderState.IDLE:
            feedback.notify(
                "Newly plugged devices show up once the recording is stopped.", kind="info"
            )
            return  # the list must keep the devices the recording still holds
        try:
            # Reopening every device's meter takes a moment; keep the page responsive meanwhile.
            await run.io_bound(c.devices.refresh)
        except USER_ERRORS as error:
            feedback.fail(error)
        _ = self.render.refresh()
        self._controls_changed()  # Record depends on which selected devices are plugged in


class DeviceNotices:
    def __init__(self, w: Window) -> None:
        self._w = w
        self._lost: frozenset[str] = frozenset()
        self._reasons: dict[str, str] = {}
        self._error: str | None = None
        self._silent: frozenset[str] = frozenset()

    def report(self, status: RecorderStatus) -> None:
        notify = self._w.feedback.notify
        devices = self._w.c.devices.listed
        for device in devices:
            if device.id in status.lost - self._lost:
                notify(
                    f"{device.name} disconnected during the recording. PyScribe keeps trying "
                    "to open it again; until then its track records silence.",
                    kind="warning",
                    timeout=10000,
                )
            elif device.id in (self._lost - status.lost) & status.devices:
                notify(f"{device.name} is back and recorded again.", kind="positive")
        self._lost = status.lost
        for device_id, reason in status.lost_reasons.items():
            if self._reasons.get(device_id) != reason:
                notify(reason, kind="warning", timeout=0, close_button="OK")
        self._reasons = dict(status.lost_reasons)
        for device in devices:
            if device.id in status.silent - self._silent:
                notify(
                    f"Nothing has played on {device.name} for a minute. On a call, the call may "
                    "use another output of the same headset (Bluetooth hands-free): select that "
                    "one too.",
                    kind="warning",
                    timeout=15000,
                    close_button="OK",
                )
        self._silent = status.silent
        if status.error is not None and status.error != self._error:
            notify(status.error, kind="negative", timeout=0, close_button="OK")
        self._error = status.error
