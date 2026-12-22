import re

from nicegui import ui
from nicegui.testing.user import User


def showing(user: User, wanted: str) -> list[ui.element]:
    """Find the shown elements that say this in whole words.

    NiceGUI's own search takes parts of words too: to it, "Paused" shows "Pause".
    """
    try:
        found = user.find(wanted).elements
    except AssertionError:
        return []
    return [element for element in found if any(map(_whole(wanted).search, _texts(element)))]


def notified(user: User, wanted: str) -> bool:
    return any(map(_whole(wanted).search, user.notify.messages))


def _whole(wanted: str) -> re.Pattern[str]:
    before = r"(?<!\w)" if wanted[0].isalnum() else ""
    after = r"(?!\w)" if wanted[-1].isalnum() else ""
    return re.compile(f"{before}{re.escape(wanted)}{after}")


def _texts(element: ui.element) -> list[str]:
    own = [getattr(element, name, "") for name in ("text", "content", "value")]
    return [str(said) for said in (*own, *element.props.values())]
