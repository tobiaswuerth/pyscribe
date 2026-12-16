import os
from datetime import datetime
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.search import Snippet, Where
from pyscribe.ui.view.describe import credited, folder_labels, short_date, snippet_parts, sources


def test_a_snippet_is_split_into_its_text_and_the_words_found() -> None:
    snippet = Snippet("Budget for the Budget review", ((0, 6), (15, 21)), Where.TRANSCRIPT)

    assert snippet_parts(snippet) == [
        ("Budget", True),
        (" for the ", False),
        ("Budget", True),
        (" review", False),
    ]


def test_a_snippet_that_ends_with_a_word_found_has_no_empty_part() -> None:
    assert snippet_parts(Snippet("the plan", ((4, 8),), Where.SUMMARY)) == [
        ("the ", False),
        ("plan", True),
    ]


def test_a_folder_without_a_name_is_named_by_its_path() -> None:
    root = Path(Path.cwd().anchor)

    assert folder_labels([root, Path("/vaults/Notes")]) == [str(root), "Notes"]


def test_two_folders_without_a_name_are_each_named_by_their_path() -> None:
    roots = [Path("C:/"), Path("D:/")] if os.name == "nt" else [Path("/"), Path("//")]

    assert folder_labels(roots) == [str(root) for root in roots]


def test_folders_whose_parents_share_a_name_are_told_apart_further_up() -> None:
    folders = [Path("/vaults/a/x/Notes"), Path("/vaults/b/x/Notes"), Path("/vaults/Notes")]

    assert folder_labels(folders) == ["a/x/Notes", "b/x/Notes", "vaults/Notes"]


def test_a_folder_whose_parent_is_a_root_is_named_by_its_path_when_its_name_is_shared() -> None:
    folders = [Path("/Notes"), Path("/vaults/Notes")]

    assert folder_labels(folders) == [str(Path("/Notes")), "vaults/Notes"]


def test_the_same_folder_twice_gets_its_whole_path_twice() -> None:
    folder = Path("/vaults/Notes")

    assert folder_labels([folder, folder]) == [str(folder), str(folder)]


_ROOTS = ("C:/", "D:/", "//server/share/", "//other/share/") if os.name == "nt" else ("/", "//")


@st.composite
def _distinct_folders(draw: st.DrawFn) -> list[Path]:
    paths = draw(
        st.lists(
            st.tuples(st.sampled_from(_ROOTS), st.lists(st.sampled_from("abx"), max_size=4)),
            max_size=8,
        )
    )
    return list(dict.fromkeys(Path(root, *names) for root, names in paths))


@given(_distinct_folders())
def test_distinct_folders_get_distinct_labels_from_the_end_of_their_paths(
    folders: list[Path],
) -> None:
    labels = folder_labels(folders)

    assert len(set(labels)) == len(folders)
    for folder, label in zip(folders, labels, strict=True):
        tails = {"/".join(folder.parts[-n:]) for n in range(1, len(folder.parts))}
        assert label == str(folder) or (label in tails and label.endswith(folder.name))


def test_a_summary_names_claudes_model_and_any_other_tool_as_it_is() -> None:
    assert credited("haiku") == "Claude Haiku"
    assert credited("Pi (anthropic/sonnet)") == "Pi (anthropic/sonnet)"


def _info(*kinds: TrackKind) -> RunInfo:
    tracks = tuple(
        TrackInfo(
            file=f"t{n}.flac", label="t", kind=kind, device_name=f"Talk {n}.mp4", sample_rate=1
        )
        for n, kind in enumerate(kinds)
    )
    created = datetime(2026, 11, 26, 9, 30).astimezone()
    return RunInfo(
        id="r", created=created, duration_s=1, state=RecordingState.COMPLETE, tracks=tracks
    )


def test_the_sources_of_a_recording_are_named_by_kind() -> None:
    assert sources(_info(TrackKind.INPUT, TrackKind.OUTPUT)) == "Microphone, System audio"
    assert sources(_info(TrackKind.INPUT, TrackKind.INPUT)) == "2 microphones"
    assert sources(_info(TrackKind.OUTPUT)) == "System audio"
    assert sources(_info(TrackKind.FILE)) == "Talk 0.mp4"


def test_a_date_names_its_year_only_when_it_is_another_one() -> None:
    created = datetime(2026, 3, 5, 9, 30).astimezone()

    assert short_date(created, year=2026) == "5 Mar, 09:30"
    assert short_date(created, year=2027) == "5 Mar 2026, 09:30"
