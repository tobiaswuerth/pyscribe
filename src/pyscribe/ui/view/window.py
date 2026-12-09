"""What every part of one window works with: the controller, feedback, the shared state."""

from dataclasses import dataclass

from pyscribe.ui.control.controller import AppController
from pyscribe.ui.ports import Clipboard, Dialogs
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
