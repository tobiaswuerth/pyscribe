from pyscribe import __version__
from pyscribe.domain.versions import is_newer
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SettingsKeeper

CHECK_EVERY_S = 24 * 3600.0
RETRY_EVERY_S = 3600.0


class Updates:
    def __init__(
        self, services: Services, settings: SettingsKeeper, current: str = __version__
    ) -> None:
        self._s = services
        self._settings = settings
        self._current = current
        self._due: float | None = None
        self._newest: str | None = None

    def claim(self) -> bool:
        if not self._settings.current.check_updates:
            return False
        now = self._s.clock()
        if self._due is not None and now < self._due:
            return False
        self._due = now + RETRY_EVERY_S
        return True

    def check(self) -> None:
        asked = self._s.clock()
        newest = self._s.newest_version()
        if newest is not None:
            self._newest = newest
            self._due = asked + CHECK_EVERY_S

    def available(self) -> str | None:
        settings, newest = self._settings.current, self._newest
        if not settings.check_updates or newest is None or newest == settings.skipped_version:
            return None
        return newest if is_newer(newest, self._current) else None

    def dismiss(self) -> None:
        if self._newest is not None:
            self._settings.update(skipped_version=self._newest)

    def set_enabled(self, *, enabled: bool) -> None:
        self._settings.update(check_updates=enabled)
