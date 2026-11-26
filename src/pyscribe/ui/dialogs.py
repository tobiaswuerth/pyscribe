"""Path dialogs for browser mode, where no native file dialog exists: the user types a path."""

from pathlib import Path

from nicegui import ui


async def _ask_path(title: str, initial: str) -> Path | None:
    with ui.dialog() as dialog, ui.card().classes("w-[36rem]"):
        ui.label(title).classes("font-medium")
        field = ui.input("Path", value=initial).classes("w-full").mark("path-input")
        with ui.row().classes("justify-end w-full"):
            ui.button("Cancel", on_click=lambda: dialog.submit(None)).props("flat")
            ui.button("OK", on_click=lambda: dialog.submit(field.value)).mark("path-ok")
    result = await dialog
    dialog.delete()
    return Path(result) if isinstance(result, str) and result.strip() else None


class TypedPathDialogs:
    async def pick_folder(self, start: Path) -> Path | None:
        return await _ask_path("Folder for recordings", str(start))

    async def pick_audio_file(self) -> Path | None:
        return await _ask_path("Audio or video file to import", "")
