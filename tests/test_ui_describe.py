import os
from pathlib import Path

from pyscribe.domain.search import Snippet, Where
from pyscribe.ui.view.describe import credited, folder_labels, snippet_parts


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


def test_a_summary_names_claudes_model_and_any_other_tool_as_it_is() -> None:
    assert credited("haiku") == "Claude Haiku (fast)"
    assert credited("Pi (anthropic/sonnet)") == "Pi (anthropic/sonnet)"
