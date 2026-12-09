"""Finding recordings by their words: case, accents and small typos aside, best hits first."""

import unicodedata
from collections.abc import Mapping

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.domain.search import Hit, Snippet, Text, Where, fold, search, terms, typos_allowed


def _no_typos(term: str, typos: int) -> Mapping[str, int]:
    del term, typos
    return {}


def _similar(words: Mapping[str, int]) -> "_Lookup":
    return _Lookup(words)


class _Lookup:
    """Similar words as a vocabulary lookup would give them: each with its number of edits."""

    def __init__(self, words: Mapping[str, int]) -> None:
        self.words = dict(words)
        self.asked: list[tuple[str, int]] = []

    def __call__(self, term: str, typos: int) -> Mapping[str, int]:
        self.asked.append((term, typos))
        return {word: edits for word, edits in self.words.items() if edits <= typos}


def _doc(run_id: str, **fields: str) -> tuple[str, dict[Where, Text]]:
    return run_id, {Where[name.upper()]: Text(text) for name, text in fields.items()}


def _ids(hits: list[Hit]) -> list[str]:
    return [hit.id for hit in hits]


def test_fold_ignores_case_and_accents() -> None:
    assert fold("Müller ÉTÉ Straße") == "muller ete strasse"


def test_terms_are_the_folded_words_of_the_query() -> None:
    assert terms("  Budget, Q3-Plan!  ") == ["budget", "q3", "plan"]
    assert terms(" ?! ") == []


def test_typos_are_allowed_from_five_letters_and_two_from_nine() -> None:
    assert [typos_allowed(word) for word in ("ab", "abcd", "abcde", "abcdefgh")] == [0, 0, 1, 1]
    assert typos_allowed("abcdefghi") == 2


def test_a_word_is_found_in_any_field_regardless_of_case_and_accents() -> None:
    docs = [
        _doc("a", title="Weekly sync"),
        _doc("b", title="Call", transcript="Speaker 1: Frau Müller kommt später."),
        _doc("c", title="Lecture", summary="## Decisions\n- Move the ROADMAP review"),
    ]

    assert _ids(search("MULLER", docs, _no_typos)) == ["b"]
    assert _ids(search("roadmap", docs, _no_typos)) == ["c"]
    assert _ids(search("sync", docs, _no_typos)) == ["a"]


def test_every_word_of_the_query_must_be_found() -> None:
    docs = [
        _doc("a", title="Budget", transcript="we talked about hiring"),
        _doc("b", title="Budget", transcript="nothing else"),
    ]

    assert _ids(search("budget hiring", docs, _no_typos)) == ["a"]


def test_a_word_matches_inside_longer_words_as_it_is_typed() -> None:
    docs = [_doc("a", transcript="the transcription finished")]

    assert _ids(search("transcr", docs, _no_typos)) == ["a"]
    assert _ids(search("script", docs, _no_typos)) == ["a"]


def test_numbers_match_whole_numbers_but_the_last_one_as_it_is_typed() -> None:
    docs = [_doc("second", details="2 Nov 2026, 10:00"), _doc("first", details="1 Nov 2026, 10:00")]

    assert _ids(search("2 Nov 2026, 10:00", docs, _no_typos)) == ["second"]
    assert _ids(search("Nov 20", docs, _no_typos)) == ["second", "first"]


def test_numbers_get_no_typos() -> None:
    lookup = _similar({"20261102": 1})

    assert search("20261101", [_doc("a", details="20261102-100000")], lookup) == []
    assert search("01_09", [_doc("a", details="2026-11-02_09-30-00")], _similar({"02_09": 1})) == []
    assert lookup.asked == []


def test_a_query_without_words_finds_everything_in_order() -> None:
    docs = [_doc("a", title="One"), _doc("b", title="Two")]

    hits = search(" ,. ", docs, _no_typos)

    assert _ids(hits) == ["a", "b"]
    assert all(hit.snippet is None for hit in hits)


def test_a_typo_finds_the_word_it_misspells_ranked_after_exact_hits() -> None:
    docs = [
        _doc("typo", transcript="the quarterly meeting"),
        _doc("exact", transcript="a meetimg of minds"),
    ]
    lookup = _similar({"meeting": 1, "meetimg": 0})

    hits = search("meetimg", docs, lookup)

    assert _ids(hits) == ["exact", "typo"]
    assert [hit.typos for hit in hits] == [0, 1]
    assert lookup.asked == [("meetimg", 1)]


def test_short_words_get_no_typos() -> None:
    lookup = _similar({"plan": 1})

    assert search("plam", [_doc("a", title="plan")], lookup) == []
    assert lookup.asked == []


def test_a_typo_must_match_a_whole_word() -> None:
    docs = [_doc("a", transcript="meetings all day")]

    assert search("meetimg", docs, _similar({"meeting": 1})) == []


def test_title_hits_rank_before_summary_hits_before_transcript_hits() -> None:
    docs = [
        _doc("transcript", title="A", transcript="the budget"),
        _doc("summary", title="B", summary="budget"),
        _doc("title", title="Budget"),
        _doc("details", title="C", details="Budget room microphone"),
    ]

    assert _ids(search("budget", docs, _no_typos)) == ["title", "details", "summary", "transcript"]


def test_equal_hits_keep_the_order_they_were_given_in() -> None:
    docs = [_doc(str(n), transcript="same words") for n in range(5)]

    assert _ids(search("words", docs, _no_typos)) == ["0", "1", "2", "3", "4"]


def test_a_hit_outside_the_title_shows_where_it_was_found() -> None:
    transcript = (
        "[00:00] Speaker 1: Welcome everyone.\n"
        "[00:05] Speaker 2: The Budget for next year is due on Friday, said Müller.\n"
        "[00:09] Speaker 1: Thanks."
    )
    docs = [_doc("a", title="Planning", transcript=transcript)]

    (hit,) = search("budget muller", docs, _no_typos)

    assert hit.snippet is not None
    assert hit.snippet.where is Where.TRANSCRIPT
    assert "\n" not in hit.snippet.text
    marked = [hit.snippet.text[start:end] for start, end in hit.snippet.marks]
    assert marked == ["Budget", "Müller"]


def test_a_long_text_is_cut_around_the_hit_at_word_boundaries() -> None:
    words = [f"word{n}" for n in range(200)]
    words[100] = "needle"
    docs = [_doc("a", transcript=" ".join(words))]

    (hit,) = search("needle", docs, _no_typos)

    assert hit.snippet is not None
    text = hit.snippet.text
    assert text.startswith("…")
    assert text.endswith("…")
    assert len(text) < 200
    assert all(part.startswith("word") or part == "needle" for part in text.strip("…").split())


def test_a_hit_in_the_title_shows_no_snippet() -> None:
    (hit,) = search("budget", [_doc("a", title="Budget", transcript="budget")], _no_typos)

    assert hit.snippet is None


def test_a_typo_hit_marks_the_word_it_found() -> None:
    docs = [_doc("a", title="Call", summary="We agreed on the quarterly review.")]

    (hit,) = search("quartrely", docs, _similar({"quarterly": 2}))

    assert hit.snippet is not None
    assert [hit.snippet.text[s:e] for s, e in hit.snippet.marks] == ["quarterly"]


def test_an_empty_field_is_searched_without_error() -> None:
    assert search("anything", [_doc("a", title="", transcript="")], _no_typos) == []


_WORD = st.text(st.characters(categories=["L", "N", "Mn", "Mc"]), min_size=1, max_size=12)


@given(st.lists(_WORD, min_size=1, max_size=30), st.data())
def test_any_word_of_a_text_finds_it_in_any_case(words: list[str], data: st.DataObject) -> None:
    word = data.draw(st.sampled_from(words))
    docs = [_doc("a", transcript=" ".join(words))]

    for query in (word, word.upper(), word.lower(), word.swapcase()):
        assert _ids(search(query, docs, _no_typos)) == ["a"]


@given(st.text(max_size=60))
def test_fold_is_idempotent(text: str) -> None:
    assert fold(fold(text)) == fold(text)


@given(st.lists(_WORD, max_size=20), st.text(max_size=20))
def test_snippet_marks_lie_within_the_snippet(words: list[str], query: str) -> None:
    docs = [_doc("a", title="x", transcript=" ".join(words))]

    for hit in search(query, docs, _no_typos):
        if hit.snippet is not None:
            assert all(0 <= s < e <= len(hit.snippet.text) for s, e in hit.snippet.marks)


def test_decomposed_accents_are_found_as_composed_ones() -> None:
    """As macOS writes them, or a program that splits a letter from its accent."""
    docs = [_doc("a", transcript="Treffen in Zu\u0308rich, e\u0301te\u0301 2026")]

    assert _ids(search("zurich", docs, _no_typos)) == ["a"]
    assert _ids(search("Zürich été", docs, _no_typos)) == ["a"]
    (hit,) = search("zurich", docs, _no_typos)
    assert hit.snippet is not None
    assert [hit.snippet.text[s:e] for s, e in hit.snippet.marks] == ["Zürich"]


def test_a_snippet_shows_twenty_characters_before_and_eighty_after_its_word() -> None:
    words = [f"w{n:02d}" for n in range(100)]  # every word and its space take four characters
    words[50] = words[90] = "hit"
    docs = [_doc("a", transcript=" ".join(words))]

    (hit,) = search("hit", docs, _no_typos)

    assert hit.snippet is not None
    assert hit.snippet.text == "…" + " ".join(words[45:71]) + "…"  # the first hit, not the last
    assert hit.snippet.marks == ((21, 24),)  # near the start, so a narrow list shows it


def test_a_short_text_is_shown_whole_on_one_line() -> None:
    docs = [_doc("a", title="T", transcript="Erste Zeile\nzweite Budget-Zeile")]

    (hit,) = search("budget", docs, _no_typos)

    assert hit.snippet is not None
    assert hit.snippet.text == "Erste Zeile zweite Budget-Zeile"
    assert [hit.snippet.text[s:e] for s, e in hit.snippet.marks] == ["Budget"]


def test_letters_that_differ_in_case_one_way_only_are_one_letter() -> None:
    assert fold("I" + chr(0x131)) == "ii"  # the dotless i is a lower-case I in Turkish


def test_of_misspellings_equally_close_the_one_in_the_title_counts() -> None:
    docs = [_doc("a", title="Quarterly", transcript="the quarterly review")]

    (hit,) = search("quartrely", docs, _similar({"quarterly": 2}))

    assert (hit.typos, hit.places, hit.snippet) == (2, 0, None)


def test_a_word_reaching_into_the_twenty_characters_before_is_left_out() -> None:
    docs = [_doc("a", transcript="x " + "a" * 50 + " hit")]

    (hit,) = search("hit", docs, _no_typos)

    assert hit.snippet == Snippet("…hit", ((1, 4),), Where.TRANSCRIPT)


def test_a_snippet_without_only_the_first_word_says_so() -> None:
    docs = [_doc("a", transcript="w" * 45 + " bb hit")]

    (hit,) = search("hit", docs, _no_typos)

    assert hit.snippet == Snippet("…bb hit", ((4, 7),), Where.TRANSCRIPT)


def test_a_snippet_without_only_the_last_word_says_so_and_marks_nothing_of_it() -> None:
    docs = [_doc("a", transcript="hit cc hit" + "z" * 90)]

    (hit,) = search("hit", docs, _no_typos)

    assert hit.snippet == Snippet("hit cc…", ((0, 3),), Where.TRANSCRIPT)


@pytest.mark.parametrize(
    "word",
    ["\u0a330", "\u0939\u093f\u0928\u094d\u0926\u0940", "Zu\u0308rich"],
    ids=["mark-nfc-keeps", "vowel-signs", "decomposed"],
)
def test_a_word_with_marks_inside_is_one_word_on_both_sides(word: str) -> None:
    docs = [_doc("a", transcript=f"Wir sprechen {word} heute")]

    (hit,) = search(word, docs, _no_typos)

    assert len(terms(word)) == 1
    assert hit.snippet is not None
    [(start, end)] = hit.snippet.marks
    assert hit.snippet.text[start:end] == unicodedata.normalize("NFC", word)


@pytest.mark.parametrize("word", ["\u013f0", "\u00bd"], ids=["l-with-middle-dot", "one-half"])
def test_a_word_that_folds_to_more_than_letters_is_found_as_typed(word: str) -> None:
    docs = [_doc("a", transcript=f"Wir sprechen {word} heute")]

    for query in (word, word.upper(), word.lower()):
        assert _ids(search(query, docs, _no_typos)) == ["a"]


def test_a_mark_on_its_own_in_a_query_is_no_word() -> None:
    docs = [_doc("a", transcript="Wir planen das Budget heute")]

    (hit,) = search("budget \u0301", docs, _no_typos)

    assert terms("budget \u0301") == ["budget"]
    assert hit.snippet is not None
    assert [hit.snippet.text[s:e] for s, e in hit.snippet.marks] == ["Budget"]


def test_a_mark_that_is_a_letter_in_capitals_is_found_in_any_case() -> None:
    word = "\u1f00\u03c1\u03c7\u1fc7"  # Greek, its last vowel with an iota under it
    docs = [_doc("a", transcript=f"Wir lesen {word} heute")]

    for query in (word, word.upper(), word.lower(), "\u03b1\u03c1\u03c7\u03b7"):
        assert _ids(search(query, docs, _no_typos)) == ["a"]
