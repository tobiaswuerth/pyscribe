from collections.abc import Awaitable, Callable

from nicegui import ui

from pyscribe.ui.view.elements import text_button
from pyscribe.ui.view.feedback import Background


class Confirmation:
    def __init__(self, background: Background, after: Callable[[], Awaitable[None]]) -> None:
        self._background = background
        self._after = after
        self._confirmed: Callable[[], Awaitable[None]] | None = None

    def render(self) -> None:
        with ui.dialog() as self.dialog, ui.card().classes("gap-2 max-w-md"):
            self.title = ui.label("").classes("text-[15px] font-semibold").mark("confirm-title")
            self.text = ui.label("").classes("ps-muted")
            with ui.row().classes("w-full justify-end pt-2"):
                text_button("Cancel", self.dialog.close)
                self.button = (
                    text_button("Delete", self.confirm, look="destroy")
                    .props("autofocus")
                    .mark("confirm")
                )

    def ask[T](
        self,
        question: str,
        detail: str,
        action: Callable[[], T],
        *,
        label: str = "Delete",
        then: Callable[[T], None] | None = None,
    ) -> None:
        async def confirmed() -> None:
            result = await self._background.offload(action)
            if result is not None and then is not None:
                then(result)

        self._confirmed = confirmed
        self.title.set_text(question)
        self.text.set_text(detail)
        self.button.set_text(label)
        _ = self.dialog.open()

    async def confirm(self) -> None:
        _ = self.dialog.close()
        confirmed, self._confirmed = self._confirmed, None
        if confirmed is not None:
            await confirmed()
        await self._after()
