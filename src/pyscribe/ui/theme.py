from dataclasses import dataclass
from importlib.resources import files

from pyscribe.ui.control.layout import STEP_NARROWEST


@dataclass(frozen=True, slots=True)
class Palette:
    bg: str
    surface: str
    card: str
    pop: str
    text: str
    muted: str
    dim: str
    accent: str
    fill: str
    destroy: str
    done: str
    sound: str
    error: str
    warning: str
    on_fill: str
    line: str
    line2: str
    seg: str
    hover: str
    sel: str
    recbg: str
    donebg: str
    stripe: str
    exline: str
    ping_r: str
    ping_b: str
    shadow: str
    speakers: tuple[str, ...]


LIGHT = Palette(
    bg="#ffffff",
    surface="#f5f5f7",
    card="#ffffff",
    pop="#ffffff",
    text="#1d1d1f",
    muted="#65656a",
    dim="#8b8b90",
    accent="#0063c6",
    fill="#0071e3",
    destroy="#c2372f",
    done="#1d7533",
    sound="#248a3d",
    error="#ce0014",
    warning="#a84300",
    on_fill="#ffffff",
    line="rgba(0,0,0,.09)",
    line2="rgba(0,0,0,.2)",
    seg="rgba(0,0,0,.055)",
    hover="rgba(0,0,0,.045)",
    sel="rgba(0,99,198,.1)",
    recbg="rgba(206,0,20,.07)",
    donebg="rgba(29,117,51,.09)",
    stripe="rgba(206,0,20,.22)",
    exline="rgba(206,0,20,.5)",
    ping_r="rgba(206,0,20,.45)",
    ping_b="rgba(0,99,198,.45)",
    shadow="rgba(0,0,0,.35)",
    speakers=(
        "#6d28d9",
        "#4d7c0f",
        "#be185d",
        "#854d0e",
        "#0f766e",
        "#7c4a2d",
        "#4338ca",
        "#a21caf",
    ),
)
DARK = Palette(
    bg="#151517",
    surface="#1c1c1f",
    card="#202024",
    pop="#2a2a2e",
    text="#f2f2f4",
    muted="#a1a1aa",
    dim="#6b6b72",
    accent="#47a1ff",
    fill="#0071e3",
    destroy="#a8433d",
    done="#30d158",
    sound="#30d158",
    error="#ff716a",
    warning="#ff9f0a",
    on_fill="#ffffff",
    line="rgba(255,255,255,.08)",
    line2="rgba(255,255,255,.2)",
    seg="rgba(255,255,255,.075)",
    hover="rgba(255,255,255,.055)",
    sel="rgba(71,161,255,.17)",
    recbg="rgba(255,113,106,.13)",
    donebg="rgba(48,209,88,.13)",
    stripe="rgba(255,113,106,.28)",
    exline="rgba(255,113,106,.6)",
    ping_r="rgba(255,113,106,.6)",
    ping_b="rgba(71,161,255,.6)",
    shadow="rgba(0,0,0,.35)",
    speakers=(
        "#c4a5ff",
        "#bef264",
        "#f9a8d4",
        "#fde047",
        "#5eead4",
        "#d6b38a",
        "#a5b4fc",
        "#f0abfc",
    ),
)
SPEAKER_COLOURS = len(LIGHT.speakers)
PRIMARY = LIGHT.fill
"""Quasar's one primary colour, which its switches and sliders use in both modes."""
NEGATIVE = LIGHT.destroy
POSITIVE = LIGHT.done
"""Quasar's colours of a message about a failure and a success, behind white text in both modes."""


def variables(palette: Palette) -> dict[str, str]:
    named = {
        "--ps-bg": palette.bg,
        "--ps-surface": palette.surface,
        "--ps-card": palette.card,
        "--ps-pop": palette.pop,
        "--ps-text": palette.text,
        "--ps-muted": palette.muted,
        "--ps-dim": palette.dim,
        "--ps-accent": palette.accent,
        "--ps-fill": palette.fill,
        "--ps-destroy": palette.destroy,
        "--ps-done": palette.done,
        "--ps-sound": palette.sound,
        "--ps-error": palette.error,
        "--ps-warning": palette.warning,
        "--ps-on-fill": palette.on_fill,
        "--ps-line": palette.line,
        "--ps-line2": palette.line2,
        "--ps-seg": palette.seg,
        "--ps-hover": palette.hover,
        "--ps-sel": palette.sel,
        "--ps-recbg": palette.recbg,
        "--ps-donebg": palette.donebg,
        "--ps-stripe": palette.stripe,
        "--ps-exline": palette.exline,
        "--ps-ping-r": palette.ping_r,
        "--ps-ping-b": palette.ping_b,
        "--ps-shadow": palette.shadow,
    }
    return named | {f"--ps-spk-{n}": c for n, c in enumerate(palette.speakers)}


def _declarations(palette: Palette) -> str:
    return " ".join(f"{name}: {value};" for name, value in variables(palette).items())


def _stylesheet() -> str:
    return files("pyscribe.ui").joinpath("theme.css").read_text(encoding="utf-8")


CSS = "\n".join(
    [
        f":root {{ {_declarations(LIGHT)} --ps-step-narrowest: {STEP_NARROWEST}px; }}",
        f"body.body--dark {{ {_declarations(DARK)} }}",
        _stylesheet(),
    ]
)
