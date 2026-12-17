from nicegui import ui

from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.bulk import BulkCommands
from pyscribe.ui.view.describe import shown_title
from pyscribe.ui.view.window import Window


class RunMenu:
    def __init__(self, w: Window, bulk: BulkCommands) -> None:
        self._w = w
        self._bulk = bulk

    def items(self, view: RunView, *, prefix: str = "") -> None:
        c, confirm, feedback = self._w.c, self._w.confirm, self._w.feedback
        run_id, title = view.id, shown_title(view, year=c.now().year)
        ui.menu_item(
            "Show in folder",
            lambda: feedback.guard(lambda: self._w.dialogs.show_folder(c.runs.run_dir(run_id))),
        ).mark(f"{prefix}show-folder:{run_id}")
        ui.menu_item(
            "Unarchive" if view.archived else "Archive",
            lambda: self._bulk.archive([run_id], archived=not view.archived),
        ).mark(f"{prefix}archive:{run_id}")
        ui.separator()
        ui.menu_item(
            "Delete recording…",
            lambda: confirm.ask(
                "Delete the recording?",
                f"\u201c{title}\u201d goes with its audio, transcript and summary. "
                "This cannot be undone.",
                lambda: c.actions.delete_run(run_id),
            ),
        ).classes("ps-error").mark(f"{prefix}delete:{run_id}")
