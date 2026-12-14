from pyscribe.audio.permission import Access, MicrophonePermission


class MicrophoneAccess:
    def __init__(self, permission: MicrophonePermission | None) -> None:
        self._permission = permission
        self._asked = False

    def ask_if_never_asked(self) -> None:
        permission = self._permission
        if permission is None or self._asked or permission.access() is not Access.NOT_ASKED:
            return
        self._asked = True
        permission.ask()

    def denied(self) -> bool:
        return self._permission is not None and self._permission.access() is Access.DENIED

    @property
    def app(self) -> str:
        return self._permission.app if self._permission else ""

    @property
    def settings_page(self) -> str:
        return self._permission.settings_page if self._permission else ""
