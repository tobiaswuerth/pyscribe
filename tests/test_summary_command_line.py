"""A command line for the user's own summarizer, split into arguments as its system splits it."""

import sys
from pathlib import Path

import pytest

from pyscribe.summary.command_line import split_command
from pyscribe.summary.prompt import Notes

FAKE = [sys.executable, str(Path(__file__).with_name("fake_cli.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"
NOTES = Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


@pytest.mark.parametrize(
    ("line", "windows", "argv"),
    [
        ('tool --a "b c"', False, ["tool", "--a", "b c"]),
        ("tool --a 'b c'", False, ["tool", "--a", "b c"]),
        (r"/opt/x\ y/tool -q", False, ["/opt/x y/tool", "-q"]),
        (
            r'"C:\Program Files\Tool\tool.exe" --a "b c"',
            True,
            [r"C:\Program Files\Tool\tool.exe", "--a", "b c"],
        ),
        (r"C:\tools\tool.exe -p", True, [r"C:\tools\tool.exe", "-p"]),
        ('tool --opt="a b" c', True, ["tool", "--opt=a b", "c"]),
        (r'tool "say \"hi\""', True, ["tool", 'say "hi"']),
        ('tool a"b c"d', True, ["tool", "ab cd"]),
        ('tool "trailing\\\\"', True, ["tool", "trailing\\"]),
        (r"tool a\\b c\\\\", True, ["tool", r"a\\b", r"c\\\\"]),
        ('tool "a ""quoted"" word"', True, ["tool", 'a "quoted" word']),
        ("tool 'single quoted'", True, ["tool", "'single", "quoted'"]),
        ('tool ""', True, ["tool", ""]),
        ('  "C:\\x y\\t.exe"   -a\t-b  ', True, ["C:\\x y\\t.exe", "-a", "-b"]),
        ("", True, []),
        ('"" x', True, ["", "x"]),
        ("tool %PATH% ^& |", True, ["tool", "%PATH%", "^&", "|"]),  # no shell runs it
        ('"tool"x y', True, ["tool", "x", "y"]),
        ("  tool -a", True, ["tool", "-a"]),
        ("tool", True, ["tool"]),
        (r"tool a\\\\\"b", True, ["tool", r'a\\"b']),  # five before a quote: two and the quote
    ],
)
def test_a_command_line_is_split_as_its_system_does(
    line: str, *, windows: bool, argv: list[str]
) -> None:
    assert split_command(line, windows=windows) == argv


@pytest.mark.parametrize("windows", [True, False], ids=["windows", "posix"])
def test_a_command_line_with_an_unclosed_quote_is_refused(*, windows: bool) -> None:
    with pytest.raises(ValueError, match="quot"):
        split_command('tool "open', windows=windows)


def test_a_quoted_program_that_is_not_closed_is_refused() -> None:
    with pytest.raises(ValueError, match="No closing quotation"):
        split_command(r'"C:\Program Files\tool.exe -a', windows=True)
