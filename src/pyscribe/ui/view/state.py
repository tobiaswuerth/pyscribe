"""What one window shows of the recordings: the list as last read, and what is selected."""

from dataclasses import dataclass, field

from pyscribe.domain.search import Hit
from pyscribe.ui.control.views import RunView


@dataclass(slots=True)
class Browsing:
    """The recordings of one window and its selection; the parts of the window share it."""

    views: list[RunView] = field(default_factory=list[RunView])
    listing_failed: bool = False
    query: str = ""
    hits: list[Hit] | None = None
    """What the search found, best first; None while nothing is searched for."""
    show_archived: bool = False
    selected: str | None = None
    marked: list[str] = field(default_factory=list[str])
    """The recordings selected in the list; with more than one, the middle offers actions on
    all of them instead of showing one."""
    anchor: str | None = None
    """Where a Shift-click range starts: the recording clicked last without Shift."""
    shown: RunView | None = None
    summarizing: set[str] = field(default_factory=set[str])
    """Recordings whose summary this window asked for and waits for."""

    def matches(self) -> list[RunView]:
        """Return the recordings the search found, best first; all of them without a search."""
        if self.hits is None:
            return list(self.views)
        by_id = {view.id: view for view in self.views}
        return [by_id[hit.id] for hit in self.hits if hit.id in by_id]

    def hit(self, run_id: str) -> Hit | None:
        return next((hit for hit in self.hits or () if hit.id == run_id), None)

    def listed(self) -> list[RunView]:
        """Return the recordings the list shows, in its order: archived ones last, when shown."""
        matches = self.matches()
        archived = [view for view in matches if view.archived] if self.show_archived else []
        return [view for view in matches if not view.archived] + archived

    def several(self) -> bool:
        return len(self.marked) > 1

    def marked_views(self) -> list[RunView]:
        """Return the selected recordings the list shows: what an action on several acts on."""
        return [view for view in self.listed() if view.id in self.marked]
