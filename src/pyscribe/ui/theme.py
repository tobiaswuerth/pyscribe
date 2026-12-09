"""The look of the PyScribe window: colour tokens for light and dark mode, and component styles.

Every colour that carries text lives in a `Palette` or in `BADGES`, so a test can check each pair
against the WCAG AA contrast of 4.5:1.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Palette:
    bg: str
    surface: str
    text: str
    muted: str
    error: str
    warning: str
    speakers: tuple[str, ...]
    """Transcript speaker colours; further speakers reuse them."""


LIGHT = Palette(
    bg="#f6f7f9",
    surface="#ffffff",
    text="#0f172a",
    muted="#586174",
    error="#b91c1c",
    warning="#92400e",
    speakers=(
        "#1d4ed8",
        "#be185d",
        "#047857",
        "#b45309",
        "#6d28d9",
        "#0e7490",
        "#b91c1c",
        "#4d7c0f",
    ),
)
DARK = Palette(
    bg="#111215",
    surface="#18191d",
    text="#e7e9ee",
    muted="#9ca3b0",
    error="#f87171",
    warning="#fbbf24",
    speakers=(
        "#60a5fa",
        "#f472b6",
        "#34d399",
        "#fbbf24",
        "#a78bfa",
        "#22d3ee",
        "#f87171",
        "#a3e635",
    ),
)
BADGE_TEXT = "#ffffff"
BADGES = {
    "recording": "#c2185b",
    "paused": "#b45309",
    "recorded": "#616161",
    "queued": "#546e7a",
    "transcribing": "#1565c0",
    "transcribed": "#2e7d32",
    "failed": "#c62828",
    "aborted": "#6d4c41",
    "interrupted": "#8e24aa",
    "unreadable": "#b71c1c",
}
"""Background of each status badge, named like the lower-cased `status_text`; text is white."""
SPEAKER_COLOURS = len(LIGHT.speakers)


def _variables(palette: Palette) -> str:
    speakers = " ".join(f"--ps-spk-{n}: {c};" for n, c in enumerate(palette.speakers))
    return (
        f"--ps-bg: {palette.bg}; --ps-surface: {palette.surface}; --ps-text: {palette.text}; "
        f"--ps-muted: {palette.muted}; --ps-error: {palette.error}; "
        f"--ps-warning: {palette.warning}; {speakers}"
    )


_COMPONENTS = """
body { background: var(--ps-bg); color: var(--ps-text); }
body.body--dark { color-scheme: dark; }  /* dark native scrollbars */
.q-header.ps-header { background: var(--ps-surface); color: var(--ps-text);
                      border-bottom: 1px solid var(--ps-border); }
.q-drawer.ps-drawer, .ps-drawer .q-drawer__content { background: var(--ps-surface); }
/* Quasar's colour classes are `!important` inside a cascade layer, which nothing outside a layer
   can outrank: elements styled here are created with color=None, so they carry none. */
.ps-muted { color: var(--ps-muted); }
.ps-error { color: var(--ps-error); }
.ps-warning { color: var(--ps-warning); }
.ps-section { font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
              color: var(--ps-muted); }
.ps-card { background: var(--ps-surface); border: 1px solid var(--ps-border); border-radius: 12px; }

.run-item { border-radius: 10px; padding: .55rem .7rem; cursor: pointer; width: 100%;
            transition: background .12s; }
.run-item:hover { background: var(--ps-hover); }
.run-item.selected { background: var(--ps-selected); }
.run-item .run-title { font-weight: 550; line-height: 1.25; }

.device-row { border-radius: 10px; padding: .5rem .6rem; cursor: pointer; width: 100%;
              border: 1px solid transparent; transition: background .12s, border-color .12s; }
.device-row:hover { background: var(--ps-hover); }
.device-row.selected { border-color: var(--ps-border); background: var(--ps-selected); }
.device-row.recording { border-color: var(--ps-rec); }
.device-row.paused { border-color: var(--ps-pause); }
.device-row.lost { border: 1px dashed var(--ps-rec); }
.run-item:focus-visible, .device-row:focus-visible { outline: 2px solid var(--ps-accent);
                                                     outline-offset: 1px; }

.rec-dot { width: .6rem; height: .6rem; border-radius: 50%; background: var(--ps-rec); flex: none;
           animation: rec-pulse 1.2s ease-in-out infinite; }
.rec-dot.still { background: var(--ps-pause); animation: none; }
@keyframes rec-pulse { 0%, 100% { opacity: 1; } 50% { opacity: .25; } }
.clock { font-variant-numeric: tabular-nums;
         font-family: ui-monospace, Menlo, Consolas, monospace; }

.title-input .q-field__native { font-size: 1.5rem; font-weight: 650; letter-spacing: -.01em; }
.title-input .q-field__native::placeholder { color: var(--ps-text); opacity: 1; }
.stat { display: inline-flex; align-items: center; gap: .35rem; padding: .2rem .6rem;
        border-radius: 999px; border: 1px solid var(--ps-border); font-size: .8rem;
        color: var(--ps-muted); }

.transcript { line-height: 1.55; }
.transcript .utt { display: grid; grid-template-columns: 4.6rem 7.5rem 1fr; gap: .25rem .75rem;
                   padding: .3rem 0; border-bottom: 1px solid var(--ps-border); }
.transcript .ts { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .78rem;
                  color: var(--ps-muted); padding-top: .15rem; }
.transcript .spk { font-size: .8rem; font-weight: 600; padding-top: .1rem; }
@media (max-width: 640px) {
  .transcript .utt { grid-template-columns: 1fr; gap: 0; }
}
svg.lane { display: block; width: 100%; height: 32px; }
.lane-axis { stroke: var(--ps-border); stroke-width: 1px; }
.lane-wave { stroke: var(--q-primary); stroke-width: 1.5px; fill: none; }
.summary h2 { font-size: 1rem; font-weight: 650; margin: .8rem 0 .3rem; }
.summary ul { margin: .2rem 0 .2rem 1.1rem; list-style: disc; }
"""


def _speaker_classes() -> str:
    return "\n".join(
        f".transcript .spk-{n} {{ color: var(--ps-spk-{n}); }}" for n in range(SPEAKER_COLOURS)
    )


def badge_class(status: str) -> str:
    """Return the CSS class that colours the badge of a status text such as "Transcribed"."""
    return f"ps-badge-{status.lower()}"


def _badge_classes() -> str:
    return "\n".join(
        f".{badge_class(name)} {{ background: {colour}; color: {BADGE_TEXT}; }}"
        for name, colour in BADGES.items()
    )


CSS = "\n".join(
    [
        ":root {",
        f"  {_variables(LIGHT)}",
        "  --ps-border: rgba(15, 23, 42, .09); --ps-hover: rgba(15, 23, 42, .045);",
        "  --ps-selected: rgba(37, 99, 235, .09); --ps-accent: #2563eb; --ps-rec: #e11d48;",
        "  --ps-pause: #f59e0b;",
        "}",
        "body.body--dark {",
        f"  {_variables(DARK)}",
        "  --ps-border: rgba(255, 255, 255, .08); --ps-hover: rgba(255, 255, 255, .05);",
        "  --ps-selected: rgba(96, 165, 250, .14); --ps-accent: #60a5fa;",
        "}",
        _COMPONENTS,
        _speaker_classes(),
        _badge_classes(),
    ]
)
