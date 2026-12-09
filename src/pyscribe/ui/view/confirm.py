"""One dialog for every destructive action: it says what will happen and waits for a yes."""

from collections.abc import Awaitable, Callable

from nicegui import ui

from pyscribe.ui.view.feedback import Background


class Confirmation:
    """Asks before an action that cannot be undone, and runs it off the event loop on a yes."""

    def __init__(self, background: Background, after: Callable[[], Awaitable[None]]) -> None:
        """`after` brings the window up to date once a confirmed action ran."""
        self._background = background
        self._after = after
        self._confirmed: Callable[[], Awaitable[None]] | None = None

    def render(self) -> None:
        with ui.dialog() as self.dialog, ui.card().classes("gap-4 max-w-md"):
            self.text = ui.label("")
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=self.dialog.close).props("outline no-caps")
                self.button = (
                    ui.button("Delete", color="negative", on_click=self.confirm)
                    .props("no-caps autofocus")
                    .mark("confirm")
                )

    def ask[T](
        self,
        question: str,
        action: Callable[[], T],
        *,
        label: str = "Delete",
        then: Callable[[T], None] | None = None,
    ) -> None:
        """Do the action once the user confirms it; `then` gets what the action returned."""

        async def confirmed() -> None:
            result = await self._background.offload(action)
            if result is not None and then is not None:
                then(result)

        self._confirmed = confirmed
        self.text.set_text(question)
        self.button.set_text(label)
        _ = self.dialog.open()

    async def confirm(self) -> None:
        _ = self.dialog.close()
        confirmed, self._confirmed = self._confirmed, None
        if confirmed is not None:
            await confirmed()
        await self._after()
