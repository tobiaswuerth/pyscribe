"""Browser mode has no native file dialog, so the user types a path."""

from pathlib import Path

from nicegui import ui

from pyscribe.ui.opener import SystemOpener

QUOTES = "\"'"


def typed_path(text: object) -> Path | None:
    # A path pasted with "Copy as path" comes in quotes.
    if not isinstance(text, str):
        return None
    path = text.strip()
    if len(path) > 1 and path[0] == path[-1] and path[0] in QUOTES:
        path = path[1:-1].strip()
    return Path(path).expanduser() if path else None


async def _ask_path(title: str, initial: str) -> Path | None:
    # At page level, not where the button sits: a refresh of the button's area must not delete
    # the open dialog and the path typed into it.
    with ui.context.client.layout, ui.dialog() as dialog, ui.card().classes("w-[36rem]"):
        ui.label(title).classes("font-medium")
        field = (
            ui.input("Path", value=initial).props("autofocus").classes("w-full").mark("path-input")
        )
        field.on("keydown.enter", lambda: dialog.submit(field.value))
        with ui.row().classes("justify-end w-full"):
            ui.button("Cancel", on_click=lambda: dialog.submit(None)).props("outline no-caps")
            ui.button("OK", on_click=lambda: dialog.submit(field.value)).props("no-caps").mark(
                "path-ok"
            )
    result = await dialog
    dialog.delete()
    return typed_path(result)


class TypedPathDialogs(SystemOpener):
    async def pick_folder(self, start: Path, title: str) -> Path | None:
        return await _ask_path(title, str(start))

    async def pick_audio_file(self) -> Path | None:
        return await _ask_path("Audio or video file to import", "")
