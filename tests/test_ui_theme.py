import pytest

from pyscribe.ui.theme import CSS, DARK, LIGHT, SPEAKER_COLOURS, Palette

AA = 4.5


def _channel(value: int) -> float:
    linear = value / 255
    return linear / 12.92 if linear <= 0.03928 else ((linear + 0.055) / 1.055) ** 2.4


def _luminance(colour: str) -> float:
    red, green, blue = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * _channel(red) + 0.7152 * _channel(green) + 0.0722 * _channel(blue)


def contrast(first: str, second: str) -> float:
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
        "accent": palette.accent,
        "done": palette.done,
    }
    return named | {f"speaker {n}": c for n, c in enumerate(palette.speakers)}


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_every_text_colour_is_readable_on_the_page_and_on_a_card(mode: str) -> None:
    palette = LIGHT if mode == "light" else DARK

    for name, colour in _text_colours(palette).items():
        for background in (palette.bg, palette.surface, palette.card):
            ratio = contrast(colour, background)
            assert ratio >= AA, f"{mode} {name} {colour} on {background} is only {ratio:.2f}:1"


@pytest.mark.parametrize("palette", [LIGHT, DARK])
def test_white_text_is_readable_on_a_filled_button(palette: Palette) -> None:
    ratio = contrast("#ffffff", palette.fill)

    assert ratio >= AA, f"white on {palette.fill} is only {ratio:.2f}:1"


def test_there_is_a_speaker_colour_for_each_speaker_class() -> None:
    assert len(LIGHT.speakers) == len(DARK.speakers) == SPEAKER_COLOURS == 8


def test_a_menu_separator_keeps_its_margins_inside_the_menu() -> None:
    [rule] = [line for line in CSS.splitlines() if line.startswith(".ps-menu .q-separator")]

    assert "margin: 5px 8px" in rule
    assert "width: auto" in rule


def test_the_style_sheet_is_built_from_these_colours() -> None:
    for palette in (LIGHT, DARK):
        for colour in (
            palette.bg,
            palette.surface,
            palette.card,
            palette.pop,
            palette.text,
            palette.muted,
            palette.dim,
            palette.accent,
            palette.fill,
            palette.done,
            palette.error,
            palette.warning,
        ):
            assert colour in CSS
        for colour in palette.speakers:
            assert colour in CSS
    for number in range(SPEAKER_COLOURS):
        assert f".transcript .spk-{number} {{ color: var(--ps-spk-{number}); }}" in CSS
