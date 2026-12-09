"""Acting on several recordings: each refusal skips that one, and the outcome says which."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.storage.runs import RunStoreError

REFUSALS = (InvalidTransitionError, ValueError, OSError, RunStoreError)
"""What refuses work on one recording: the transcription of a stored recording, whose audio is
kept regardless, or one recording of several, which is skipped while the others go on."""


@dataclass(frozen=True, slots=True)
class Outcome:
    """What an action on several recordings did."""

    done: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    """Each recording the action refused, with the reason."""


def each(run_ids: Iterable[str], action: Callable[[str], object]) -> Outcome:
    """Apply the action to each recording; one it refuses is skipped, not the rest with it."""
    done: list[str] = []
    skipped: list[tuple[str, str]] = []
    for run_id in run_ids:
        try:
            action(run_id)
        except REFUSALS as error:
            skipped.append((run_id, str(error)))
        else:
            done.append(run_id)
    return Outcome(tuple(done), tuple(skipped))
