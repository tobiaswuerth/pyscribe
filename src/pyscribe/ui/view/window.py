from dataclasses import dataclass

from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.views import RunView
from pyscribe.ui.ports import Clipboard, Dialogs, WindowPlacing
from pyscribe.ui.view.confirm import Confirmation
from pyscribe.ui.view.feedback import Background, Feedback
from pyscribe.ui.view.state import Browsing


@dataclass(frozen=True, slots=True)
class Window:
    c: AppController
    feedback: Feedback
    background: Background
    state: Browsing
    confirm: Confirmation
    dialogs: Dialogs
    clipboard: Clipboard
    placing: WindowPlacing | None

    def summarizing(self, view: RunView) -> bool:
        # The automation writes only a first summary, and stays on a recording for a moment after.
        automatic = self.c.automatic.summarizing == view.id and view.notes.summary is None
        return view.id in self.state.summarizing or automatic
