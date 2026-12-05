"""The window's colours: every text colour is readable on its background (WCAG AA, 4.5:1)."""

from datetime import UTC, datetime

import pytest

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.ui.formatting import status_text
from pyscribe.ui.theme import (
    BADGE_TEXT,
    BADGES,
    CSS,
    DARK,
    LIGHT,
    SPEAKER_COLOURS,
    Palette,
    badge_class,
)

AA = 4.5
INFO = RunInfo(
    id="2026-11-26_09-30-00",
    created=datetime(2026, 11, 26, 9, 30, tzinfo=UTC),
    duration_s=1,
    state=RecordingState.COMPLETE,
    tracks=(),
)


def _channel(value: int) -> float:
    linear = value / 255
    return linear / 12.92 if linear <= 0.03928 else ((linear + 0.055) / 1.055) ** 2.4


def _luminance(colour: str) -> float:
    red, green, blue = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * _channel(red) + 0.7152 * _channel(green) + 0.0722 * _channel(blue)


def contrast(first: str, second: str) -> float:
    """Return the WCAG contrast ratio of two #rrggbb colours."""
    lighter, darker = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_the_contrast_of_black_on_white_is_the_maximum_and_of_a_colour_on_itself_one() -> None:
    assert contrast("#000000", "#ffffff") == pytest.approx(21)
    assert contrast("#ffffff", "#000000") == pytest.approx(21)
    assert contrast("#777777", "#777777") == pytest.approx(1)
    assert contrast("#767676", "#ffffff") == pytest.approx(4.54, abs=0.01)


def _text_colours(palette: Palette) -> dict[str, str]:
    named = {
        "text": palette.text,
        "muted": palette.muted,
        "error": palette.error,
        "warning": palette.warning,
    }
    return named | {f"speaker {n}": c for n, c in enumerate(palette.speakers)}


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_every_text_colour_is_readable_on_the_page_and_on_a_card(mode: str) -> None:
    palette = LIGHT if mode == "light" else DARK

    for name, colour in _text_colours(palette).items():
        for background in (palette.bg, palette.surface):
            ratio = contrast(colour, background)
            assert ratio >= AA, f"{mode} {name} {colour} on {background} is only {ratio:.2f}:1"


def test_white_text_is_readable_on_every_status_badge() -> None:
    for name, colour in BADGES.items():
        ratio = contrast(BADGE_TEXT, colour)
        assert ratio >= AA, f"badge {name} {colour} is only {ratio:.2f}:1"


def test_every_status_the_window_can_show_has_a_badge_colour() -> None:
    shown = {
        status_text(INFO, None, recording=RecorderState.RECORDING),
        status_text(INFO, None, recording=RecorderState.PAUSED),
        status_text(None, None, recording=None),
        status_text(
            INFO.model_copy(update={"state": RecordingState.INTERRUPTED}), None, recording=None
        ),
        status_text(INFO, None, recording=None),
        *(status_text(INFO, JobStatus(state=state), recording=None) for state in JobState),
    }

    assert {text.lower() for text in shown} == set(BADGES)


def test_there_is_a_speaker_colour_for_each_speaker_class() -> None:
    assert len(LIGHT.speakers) == len(DARK.speakers) == SPEAKER_COLOURS == 8


def test_the_style_sheet_is_built_from_these_colours() -> None:
    for palette in (LIGHT, DARK):
        for colour in (palette.bg, palette.surface, palette.text, palette.muted, palette.error):
            assert colour in CSS
        for colour in palette.speakers:
            assert colour in CSS
    for name, colour in BADGES.items():
        assert f".{badge_class(name)} {{ background: {colour}; color: {BADGE_TEXT}; }}" in CSS
    for number in range(SPEAKER_COLOURS):
        assert f".transcript .spk-{number} {{ color: var(--ps-spk-{number}); }}" in CSS


def test_no_two_statuses_share_a_badge_colour() -> None:
    assert len(set(BADGES.values())) == len(BADGES)
