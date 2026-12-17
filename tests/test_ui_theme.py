import re
from itertools import product
from pathlib import Path
from typing import get_args

import pytest

from pyscribe.ui import view
from pyscribe.ui.theme import CSS, DARK, LIGHT, SPEAKER_COLOURS, Palette, variables
from pyscribe.ui.view.elements import Look

AA = 4.5
NON_TEXT = 3.0
"""WCAG's least contrast for marks that carry meaning, such as a step's dot."""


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
    for fill in (palette.fill, palette.destroy, LIGHT.done):
        ratio = contrast("#ffffff", fill)

        assert ratio >= AA, f"white on {fill} is only {ratio:.2f}:1"


@pytest.mark.parametrize("palette", [LIGHT, DARK])
def test_the_green_of_sound_stands_out_from_every_background(palette: Palette) -> None:
    for background in (palette.bg, palette.surface, palette.card):
        ratio = contrast(palette.sound, background)
        assert ratio >= NON_TEXT, f"{palette.sound} on {background} is only {ratio:.2f}:1"


def test_no_view_gives_a_widget_a_colour_of_its_own() -> None:
    sources = Path(view.__file__).parent.parent.rglob("*.py")
    named = [
        f"{source.name}: {found}"
        for source in sources
        for found in re.findall(r"color=\"\w+\"|\"outline\b", source.read_text(encoding="utf-8"))
    ]

    assert named == []


_TINTED = ("sel", "seg", "recbg", "donebg", "hover")
"""The see-through backgrounds text sits on: a selected row, a button, a recording, a hover."""


def _tints(mode: str) -> dict[str, tuple[int, int, int, float]]:
    start = ":root {" if mode == "light" else "body.body--dark {"
    [line] = [line for line in CSS.splitlines() if line.startswith(start) and "--ps-sel" in line]
    found = re.findall(r"--ps-([\w-]+): rgba\((\d+),(\d+),(\d+),([.\d]+)\)", line)
    return {name: (int(r), int(g), int(b), float(a)) for name, r, g, b, a in found}


def _over(tint: tuple[int, int, int, float], background: str) -> str:
    *rgb, alpha = tint
    base = (int(background[i : i + 2], 16) for i in (1, 3, 5))
    mixed = (round(c * alpha + b * (1 - alpha)) for c, b in zip(rgb, base, strict=True))
    return "#" + "".join(f"{c:02x}" for c in mixed)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_text_is_readable_on_every_tinted_background(mode: str) -> None:
    palette = LIGHT if mode == "light" else DARK
    tints = _tints(mode)
    texts = {k: v for k, v in _text_colours(palette).items() if not k.startswith("speaker")}

    for tint, base, (name, colour) in product(_TINTED, ("bg", "surface", "card"), texts.items()):
        background = _over(tints[tint], getattr(palette, base))
        ratio = contrast(colour, background)
        assert ratio >= AA, f"{mode} {name} on {tint} over {base} is only {ratio:.2f}:1"


@pytest.mark.parametrize("palette", [LIGHT, DARK])
def test_the_grey_of_pending_marks_stands_out_from_every_background(palette: Palette) -> None:
    for background in (palette.bg, palette.surface, palette.card):
        ratio = contrast(palette.dim, background)
        assert ratio >= NON_TEXT, f"{palette.dim} on {background} is only {ratio:.2f}:1"


def _style_classes(text: str) -> set[str]:
    return set(re.findall(r"(?<![-\w])ps-[a-z0-9-]+", text))


def test_every_style_class_the_window_uses_is_styled_and_every_style_is_used() -> None:
    views = "".join(
        path.read_text(encoding="utf-8") for path in Path(view.__file__).parent.glob("*.py")
    )
    used = _style_classes(views) | {f"ps-{look}" for look in get_args(Look)}
    animations = set(re.findall(r"@keyframes (ps-[a-z0-9-]+)", CSS))
    styled = _style_classes(CSS) - animations

    assert sorted(used - styled) == []
    assert sorted(styled - used) == []


def test_no_class_that_sets_its_own_display_is_put_on_a_row_or_a_column() -> None:
    """Rows and columns are flex boxes; a class's display would lay their children out anew."""
    displaying = set(re.findall(r"\.(ps-[\w-]+)\s*\{[^}]*\bdisplay:", CSS))
    sources = "\n".join(
        path.read_text(encoding="utf-8") for path in Path(view.__file__).parent.glob("*.py")
    )
    flexed = re.findall(r'ui\.(?:row|column)\([^)]*\)\.classes\(\s*"([^"]*)"', sources)

    assert {name for classes in flexed for name in classes.split()} & displaying == set()


def test_there_is_a_speaker_colour_for_each_speaker_class() -> None:
    assert len(LIGHT.speakers) == len(DARK.speakers) == SPEAKER_COLOURS == 8


def test_a_menu_separator_keeps_its_margins_inside_the_menu() -> None:
    [rule] = [line for line in CSS.splitlines() if line.startswith(".ps-menu .q-separator")]

    assert "margin: 5px 8px" in rule
    assert "width: auto" in rule


def test_the_search_text_keeps_off_the_edges_of_its_filled_box() -> None:
    [rule] = [
        line for line in CSS.splitlines() if line.startswith(".ps-search .q-field__control {")
    ]

    assert "padding: 0 4px 0 10px;" in rule


def test_the_steps_scroll_sideways_in_a_card_narrower_than_they_are() -> None:
    [rule] = [line for line in CSS.splitlines() if line.startswith(".ps-steps {")]

    assert "width: 100%;" in rule
    assert "overflow-x: auto;" in rule


def test_the_steps_share_the_width_of_their_card_but_keep_their_narrowest() -> None:
    start = CSS.index("\n.ps-steps {") + 1
    rule = CSS[start : CSS.index("}", start)]

    assert "width: 100%;" in rule
    assert "grid-auto-columns: minmax(var(--ps-step-narrowest), 1fr);" in rule


def test_the_notes_field_takes_the_height_the_page_leaves_it() -> None:
    start = CSS.index("\n.ps-user-notes {") + 1
    rule = CSS[start : CSS.index("}", start)]

    assert "flex: 1 1 auto;" in rule
    assert "min-height: 240px;" in rule
    assert ".ps-user-notes .q-field__control { flex: 1 1 auto; }" in CSS
    assert ".ps-user-notes .q-field__native { align-self: stretch; resize: none; }" in CSS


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
            palette.destroy,
            palette.done,
            palette.sound,
            palette.error,
            palette.warning,
        ):
            assert colour in CSS
        for colour in palette.speakers:
            assert colour in CSS
    for number in range(SPEAKER_COLOURS):
        assert f".transcript .spk-{number} {{ color: var(--ps-spk-{number}); }}" in CSS


def test_every_variable_the_style_sheet_uses_is_set_by_both_themes() -> None:
    used = set(re.findall(r"var\((--ps-[\w-]+)\)", CSS))
    set_by_the_sheet = set(re.findall(r"(--ps-[\w-]+):", CSS))
    sets_the_theme = {"light": set(variables(LIGHT)), "dark": set(variables(DARK))}

    for mode, names in sets_the_theme.items():
        assert sorted(used - names - set_by_the_sheet) == [], mode
    assert sets_the_theme["light"] == sets_the_theme["dark"]


def test_every_variable_the_themes_set_is_used_by_the_style_sheet() -> None:
    used = set(re.findall(r"var\((--ps-[\w-]+)\)", CSS))

    for palette in (LIGHT, DARK):
        assert sorted(set(variables(palette)) - used) == []


def test_the_style_sheet_holds_no_colour_of_its_own() -> None:
    sheet = Path(__file__).parents[1].joinpath("src", "pyscribe", "ui", "theme.css")
    body = re.sub(r"/\*.*?\*/", "", sheet.read_text(encoding="utf-8"), flags=re.DOTALL)

    assert re.findall(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", body) == []


def test_a_button_s_icon_sits_as_close_to_its_label_as_the_label_s_parts() -> None:
    assert ".q-btn.ps-btn .q-btn__content { gap: 6px; flex-wrap: nowrap; }" in CSS
    assert ".q-btn.ps-btn .q-icon.on-left, .q-btn.ps-btn .q-icon.on-right { margin: 0; }" in CSS


def test_recorded_sound_is_red_a_step_that_can_wait_grey_and_a_removal_red_text() -> None:
    assert ".ps-lane path { stroke: var(--ps-error); stroke-width: 2px; fill: none; }" in CSS
    assert ".ps-dot.ready { border-color: var(--ps-muted); }" in CSS
    assert ".q-btn.ps-remove { background: transparent; color: var(--ps-error); }" in CSS
