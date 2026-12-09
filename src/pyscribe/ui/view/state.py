from dataclasses import dataclass, field

from pyscribe.domain.search import Hit
from pyscribe.ui.control.views import RunView


@dataclass(slots=True)
class Browsing:
    views: list[RunView] = field(default_factory=list[RunView])
    listing_failed: bool = False
    query: str = ""
    hits: list[Hit] | None = None
    show_archived: bool = False
    selected: str | None = None
    marked: list[str] = field(default_factory=list[str])
    anchor: str | None = None
    shown: RunView | None = None
    summarizing: set[str] = field(default_factory=set[str])

    def matches(self) -> list[RunView]:
        if self.hits is None:
            return list(self.views)
        by_id = {view.id: view for view in self.views}
        return [by_id[hit.id] for hit in self.hits if hit.id in by_id]

    def hit(self, run_id: str) -> Hit | None:
        return next((hit for hit in self.hits or () if hit.id == run_id), None)

    def listed(self) -> list[RunView]:
        matches = self.matches()
        archived = [view for view in matches if view.archived] if self.show_archived else []
        return [view for view in matches if not view.archived] + archived

    def several(self) -> bool:
        return len(self.marked) > 1

    def marked_views(self) -> list[RunView]:
        return [view for view in self.listed() if view.id in self.marked]
