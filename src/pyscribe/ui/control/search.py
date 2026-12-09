"""The search over the recordings: each one's words read once and kept until they change.

The one module that imports rapidfuzz, which finds the words a misspelled query word may mean.
"""

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rapidfuzz import process
from rapidfuzz.distance import OSA

from pyscribe.domain.search import Hit, Text, Where, search
from pyscribe.storage.runs import TRANSCRIPT_TXT, RunStore
from pyscribe.ui.control.views import RunView
from pyscribe.ui.formatting import format_created

_UNREADABLE = (OSError, UnicodeDecodeError)


@dataclass(frozen=True, slots=True)
class _Indexed:
    key: tuple[object, ...]
    """What the fields were made of: the title, the details, the summary, the transcript's stamp."""
    fields: dict[Where, Text]


class RunSearch:
    """Finds recordings by what they hold, for every window; reads a transcript once it changed."""

    def __init__(self, store: RunStore) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._indexed: dict[str, _Indexed] = {}
        self._vocabulary: list[str] | None = None
        """Every word of the recordings, for looking up misspellings; None until it is needed."""

    def find(self, query: str, views: Sequence[RunView]) -> list[Hit]:
        """Return the recordings that hold every word of the query, best first, else in order.

        It reads the transcripts not read before or changed since: call it off the event loop.
        """
        with self._lock:
            documents = [(view.id, self._fields(view)) for view in views]
            listed = {view.id for view in views}
            for gone in self._indexed.keys() - listed:
                del self._indexed[gone]
                self._vocabulary = None
            return search(query, documents, self._similar)

    def _fields(self, view: RunView) -> dict[Where, Text]:
        stamp = self._stamp(view.id)
        summary = view.notes.summary.markdown if view.notes.summary else ""
        key = (view.title, _details(view), summary, stamp)
        indexed = self._indexed.get(view.id)
        if indexed is not None and indexed.key == key:
            return indexed.fields
        transcript = self._transcript(view.id) if stamp is not None else ""
        fields = {
            Where.TITLE: Text(view.title),
            Where.DETAILS: Text(_details(view)),
            Where.SUMMARY: Text(summary),
            Where.TRANSCRIPT: Text(transcript or ""),
        }
        if transcript is not None:  # one that cannot be read is tried again next time
            self._indexed[view.id] = _Indexed(key, fields)
            self._vocabulary = None
        return fields

    def _stamp(self, run_id: str) -> tuple[int, int] | None:
        try:
            stat = (self._store.folders.run_dir(run_id) / TRANSCRIPT_TXT).stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _transcript(self, run_id: str) -> str | None:
        try:
            return self._store.folders.read(run_id, TRANSCRIPT_TXT)
        except _UNREADABLE:
            return None

    def _similar(self, term: str, typos: int) -> Mapping[str, int]:
        if self._vocabulary is None:
            words: set[str] = set()
            for indexed in self._indexed.values():
                for text in indexed.fields.values():
                    words |= text.vocabulary
            self._vocabulary = sorted(words)
        found = process.extract(
            term, self._vocabulary, scorer=OSA.distance, score_cutoff=typos, limit=None
        )
        return {word: int(edits) for word, edits, _ in found}


def _details(view: RunView) -> str:
    if view.info is None:
        return view.id
    devices = [part for track in view.info.tracks for part in (track.label, track.device_name)]
    return " ".join([format_created(view.info.created), *devices, view.id])
