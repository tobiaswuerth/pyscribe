from collections import Counter
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from sample_repo import MARK, write_repo

from tools.files import python_files
from tools.prose import accepted_prose, compare_prose, found_prose, prose, said

SOURCE = (
    '"""The module."""\n'
    "\n"
    f"{MARK} A reason that spans\n"
    f"{MARK}   two lines.\n"
    "LIMIT = 3\n"
    '"""What the limit is."""\n'
    "\n"
    "\n"
    "class Thing:\n"
    '    """A thing.\n'
    "\n"
    "    More about it.\n"
    '    """\n'
    "\n"
    "    def go(self) -> None:\n"
    f"        x = 1  {MARK} a trailing comment\n"
    f"        {MARK} a comment in the body\n"
    '        """A string as a statement."""\n'
)
UNACCEPTED = (
    "is not accepted in tools/allowed_prose.toml: say it in the code (a name, a type, a test or a "
    "check) or delete it; accept only what neither can say, under its kind (why, outside or shown)."
)


def _unaccepted(path: str, quoted: str, count: int) -> str:
    return f"{path}: {quoted} x{count} {UNACCEPTED}"


def test_comments_and_docstrings_are_prose_each_on_one_line() -> None:
    assert said(SOURCE) == [
        "A reason that spans two lines.",
        "a trailing comment",
        "a comment in the body",
        "The module.",
        "What the limit is.",
        "A thing. More about it.",
        "A string as a statement.",
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (f"x = 1  {MARK} noqa: S603\n", []),
        (f"x = 1  {MARK} type: ignore[arg-type]\n", []),
        (f"x = 1  {MARK} noqa: S603 - a fixed argument list\n", ["a fixed argument list"]),
        (f"{MARK}!/usr/bin/env python\n", []),
        (f"{MARK}\nx = 1\n", []),
        (f"x = '{MARK} not a comment'\n", []),
        ("...\n", []),
        ('b"bytes"\n', []),
        ("1\n", []),
    ],
)
def test_switches_markers_and_strings_in_code_are_not_prose(
    source: str, expected: list[str]
) -> None:
    assert said(source) == expected


def test_comment_lines_are_one_text_only_when_adjacent_and_aligned() -> None:
    source = (
        f"{MARK} first\n"
        "\n"
        f"{MARK} second\n"
        f"x = 1   {MARK} third\n"
        f"        {MARK} fourth\n"
        f"y = 2   {MARK} fifth\n"
        "if x:\n"
        "    y = 1\n"
        f"    {MARK} sixth\n"
        f"{MARK} seventh\n"
        f"{MARK} noqa\n"
        f"{MARK} eighth\n"
        "z = 2\n"
    )

    assert said(source) == [
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
    ]


def test_accepted_prose_is_read_by_file_and_kind_on_one_line() -> None:
    listed = (
        '["a.py"]\n'
        'why = ["A reason,  wrapped\\n over lines.", "Twice."]\n'
        'outside = ["Twice."]\n'
        '["b.pyi"]\n'
        'shown = ["Shown."]\n'
    )

    assert accepted_prose(listed) == Counter(
        {
            ("a.py", "A reason, wrapped over lines."): 1,
            ("a.py", "Twice."): 2,
            ("b.pyi", "Shown."): 1,
        }
    )
    assert accepted_prose("") == Counter()


@pytest.mark.parametrize(
    ("listed", "error", "problem"),
    [
        (
            '["a.py"]\nwhat = ["x"]\n',
            ValueError,
            "a.py: 'what' is not a kind of prose; use why, outside or shown",
        ),
        ('["a.py"]\nwhy = "x"\n', TypeError, "a.py: why must be a list of texts"),
        ('["a.py"]\nwhy = [1]\n', TypeError, "a.py: why must be a list of texts"),
        ('"a.py" = "x"\n', TypeError, "a.py must be a table of kinds"),
        ('["a.py"]\nwhy = []\n', ValueError, "a.py: why lists no text; delete it"),
        ('["a.py"]\n', ValueError, "a.py lists no text; delete it"),
    ],
)
def test_an_accepted_text_needs_a_known_kind_and_a_list(
    listed: str, error: type[Exception], problem: str
) -> None:
    with pytest.raises(error, match=f"^tools/allowed_prose.toml: {problem}"):
        accepted_prose(listed)


def test_prose_must_be_accepted_and_what_is_accepted_must_stay_in_the_code() -> None:
    found = Counter({("b.py", "New."): 1, ("a.py", "Kept."): 2, ("d.py", "Once."): 1})
    accepted = Counter({("a.py", "Kept."): 1, ("c.py", "Gone."): 1, ("d.py", "Once."): 2})

    assert compare_prose(found, accepted) == [
        _unaccepted("a.py", '"Kept."', 2),
        _unaccepted("b.py", '"New."', 1),
        'tools/allowed_prose.toml: c.py has 0 of "Gone.", not 1; update the entry.',
        'tools/allowed_prose.toml: d.py has 1 of "Once.", not 2; update the entry.',
    ]


@given(st.text(st.characters(exclude_categories=["Cs"]), min_size=1))
@example('Quote " backslash \\ delete \x7f tab\tend')
def test_a_text_reported_goes_into_the_list_as_it_is_shown(text: str) -> None:
    one_line = " ".join(text.split())
    [problem] = compare_prose(Counter({("a.py", one_line): 1}), Counter()) if one_line else [""]
    quoted = problem.removeprefix("a.py: ").removesuffix(f" x1 {UNACCEPTED}")

    listed = f'["a.py"]\nwhy = [{quoted}]\n' if one_line else ""

    assert accepted_prose(listed) == Counter({("a.py", one_line): 1} if one_line else {})


def test_the_prose_of_a_repository_is_checked_against_what_it_accepts(tmp_path: Path) -> None:
    accepted = '["src/m.py"]\nwhy = ["Kept for a reason."]\n'
    root = write_repo(
        tmp_path,
        {
            "src/m.py": f"x = 1  {MARK} Kept for a reason.\n",
            "tools/allowed_prose.toml": accepted,
        },
    )
    assert prose(root) == []

    (root / "src" / "m.py").write_text(f'"""New."""\nx = 1  {MARK} Kept for a reason.\n', "utf-8")
    (root / "typings").mkdir()
    (root / "typings" / "lib.pyi").write_text(f"{MARK} About the library.\n", "utf-8")

    assert [p.split(":", 1)[0] for p in prose(root)] == ["src/m.py", "typings/lib.pyi"]
    assert found_prose(root, python_files(root)) == Counter(
        {
            ("src/m.py", "New."): 1,
            ("src/m.py", "Kept for a reason."): 1,
            ("typings/lib.pyi", "About the library."): 1,
        }
    )
