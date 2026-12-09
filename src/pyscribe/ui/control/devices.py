"""The microphones and speakers: listed, metered, selected, and looked for while missing."""

import threading
from collections.abc import Callable
from contextlib import suppress

from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SettingsKeeper

LOOK_FIRST_S = 4.0
LOOK_LONGEST_S = 30.0
"""Selected devices that are not plugged in are looked for after LOOK_FIRST_S, then twice as long
after each look that does not find them, up to this: a look reopens every meter."""


class DeviceLooks:
    """When to list the devices again to find selected ones that are missing."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._looking_for: frozenset[str] = frozenset()
        """The selected devices that were missing when last asked; looked for until found."""
        self._wait = LOOK_FIRST_S
        self._next = 0.0

    def claim(self, missing: frozenset[str], *, idle: Callable[[], bool]) -> bool:
        """Say whether to look now for the `missing` devices; True claims the look.

        Not while recording (`idle` says): the list must keep the devices the recording holds.
        """
        now = self._clock()
        with self._lock:
            if missing != self._looking_for:
                self._looking_for, self._wait = missing, LOOK_FIRST_S
                self._next = now + LOOK_FIRST_S
            if not missing or now < self._next:
                return False
            if not idle():
                return False
            self._wait = min(2 * self._wait, LOOK_LONGEST_S)
            self._next = now + self._wait
            return True


def _missing(selected: set[str], listed: list[AudioDevice]) -> frozenset[str]:
    return frozenset(selected - {d.id for d in listed})


class Devices:
    """The devices the computer has, their meters, and which of them are selected to record."""

    def __init__(self, services: Services, settings: SettingsKeeper) -> None:
        self._s = services
        self._settings = settings
        self.listed: list[AudioDevice] = []
        self.error: str | None = None
        """Why the devices could not be listed last time, else None."""
        self.selected: set[str] = set(settings.current.selected_devices)
        self._looks = DeviceLooks(services.clock)
        self.listing = threading.Lock()
        """Held while the devices are listed or a recording starts with them, so a recording
        never starts from a list that is being replaced."""

    def refresh(self) -> None:
        with self.listing:
            self._list()

    def look_for(self) -> None:
        """List the devices again for a look that `claim_look` granted.

        Skipped while a listing or the start of a recording is under way, or once a recording
        started: the list must keep the devices it holds. A list that cannot be read is reported
        as `error`, which the devices pane shows.
        """
        if not self.listing.acquire(blocking=False):
            return
        try:
            if self._s.recorder.status().state is RecorderState.IDLE:
                with suppress(OSError):
                    self._list()
        finally:
            self.listing.release()

    def _list(self) -> None:
        # The audio API only sees newly plugged devices once every stream is closed.
        self._s.monitor.close()
        try:
            self.listed = self._s.backend.list_devices()
        except OSError as error:
            self.error = str(error)
            raise
        else:
            self.error = None
        finally:
            self._s.monitor.watch(self.listed)

    def levels(self) -> dict[str, float]:
        """Live meter level 0..1 of every device, selected or not; revives stopped meters.

        Seeing which device is active makes the right one easy to pick.
        """
        self._s.monitor.revive()
        return self._s.monitor.levels()

    def problems(self) -> dict[str, str]:
        return self._s.monitor.problems()

    def of_kind(self, kind: DeviceKind) -> list[AudioDevice]:
        return [d for d in self.listed if d.kind is kind]

    def missing(self) -> list[str]:
        """Name the selected devices that are not plugged in, so a grey Record button says why."""
        return sorted(
            device_id.split(":", 1)[-1] for device_id in _missing(self.selected, self.listed)
        )

    def claim_look(self) -> bool:
        """Say whether to list the devices again now, to find selected ones that are missing.

        So a device that comes back (plugged in again, a KVM switch turned back) shows up without
        Refresh. A True claims the look, so of several windows asking only one lists the devices.
        """
        return self._looks.claim(
            _missing(self.selected, self.listed),
            idle=lambda: self._s.recorder.status().state is RecorderState.IDLE,
        )

    def toggle(self, device_id: str) -> None:
        device = next((d for d in self.listed if d.id == device_id), None)
        if device is None:
            msg = "That device is no longer available. Refresh the device list."
            raise ValueError(msg)
        status = self._s.recorder.status()
        recording = status.state is not RecorderState.IDLE
        if device_id in self.selected:
            if recording:
                if status.devices == {device_id}:
                    msg = "A recording needs at least one device. Stop the recording instead."
                    raise InvalidTransitionError(msg)
                self._s.recorder.remove_device(device_id)
            self.selected.discard(device_id)
        else:
            if recording:
                self._s.recorder.add_device(device)
            self.selected.add(device_id)
        self._settings.update(selected_devices=tuple(sorted(self.selected)))
