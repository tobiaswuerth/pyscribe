import json
import sys
from pathlib import Path

import pytest
from hang_guards import WAIT_S

from pyscribe.summary.claude_cli import ClaudeCli
from pyscribe.summary.prompt import SummaryError
from pyscribe.summary.runner import Runner

FAKE = [sys.executable, str(Path(__file__).with_name("fake_claude.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"


@pytest.mark.parametrize(
    ("answer", "kind"),
    [("[]", "list"), ("null", "NoneType"), ('"x"', "str"), ("7", "int"), ("true", "bool")],
)
def test_an_answer_that_is_not_an_object_is_reported_not_crashed_on(
    answer: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "raw")
    monkeypatch.setenv("FAKE_CLAUDE_JSON", answer)

    unexpected = rf"^Claude returned an unexpected answer \({kind}\); try again\.$"
    with pytest.raises(SummaryError, match=unexpected):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )


@pytest.mark.parametrize("mode", ["string_title", "list_summary"])
def test_a_title_or_summary_that_is_not_text_is_reported(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)

    with pytest.raises(SummaryError, match=r"unexpected answer.*try again"):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )


def test_a_title_from_claude_is_one_clean_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "raw")
    title = "Budget\n## Injected\x7f heading"
    reply = {"structured_output": {"title": title, "summary_markdown": "M"}}
    monkeypatch.setenv("FAKE_CLAUDE_JSON", json.dumps(reply))

    assert (
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S))
        .summarize(TRANSCRIPT, "haiku", language="German")
        .title
        == "Budget ## Injected heading"
    )


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (
            {"is_error": True, "result": "Budget spent", "structured_output": {"title": "T"}},
            r"could not summarize: Budget spent$",
        ),
        ({"is_error": True, "subtype": "error_max_turns"}, r"summarize: error_max_turns$"),
        ({"is_error": True}, r"could not summarize: no answer$"),
        ({"structured_output": {"title": "T", "summary_markdown": " "}}, "empty summary"),
    ],
    ids=["error-with-output", "subtype-only", "no-detail", "title-without-summary"],
)
def test_an_error_or_half_answer_is_reported(
    reply: dict[str, object], error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "raw")
    monkeypatch.setenv("FAKE_CLAUDE_JSON", json.dumps(reply))

    with pytest.raises(SummaryError, match=error):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )


@pytest.mark.parametrize("mode", ["raw", "crash"])
def test_long_error_details_are_cut_to_500_characters(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    monkeypatch.setenv("FAKE_CLAUDE_JSON", json.dumps({"is_error": True, "result": "q" * 600}))
    monkeypatch.setenv("FAKE_CLAUDE_STDERR", "q" * 600)

    with pytest.raises(SummaryError) as raised:
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )

    assert str(raised.value).count("q") == 500


@pytest.mark.parametrize("sign", ["[", "1"], ids=["nested-too-deep", "too-long-a-number"])
def test_an_answer_past_what_python_reads_is_reported_not_crashed_on(
    sign: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "raw")
    monkeypatch.setenv("FAKE_CLAUDE_JSON", sign * 30_000)  # a Windows variable holds 32767

    with pytest.raises(SummaryError, match="Claude Code failed"):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )


def test_an_error_that_is_no_utf_8_is_still_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "garbled")

    failed = r"^Claude Code failed \(exit code 1\): claude: fatal \ufffd$"
    with pytest.raises(SummaryError, match=failed):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )


@pytest.mark.parametrize(
    "structured",
    [{}, {"summary_markdown": "## Summary"}, {"title": "Plan"}],
    ids=["nothing", "no-title", "no-summary"],
)
def test_an_answer_missing_its_title_or_summary_is_reported_as_empty(
    structured: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "raw")
    monkeypatch.setenv("FAKE_CLAUDE_JSON", json.dumps({"structured_output": structured}))

    with pytest.raises(SummaryError, match=r"^Claude returned an empty summary; try again\.$"):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )
