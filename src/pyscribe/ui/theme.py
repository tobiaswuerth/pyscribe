from dataclasses import dataclass

STEP_NARROWEST = 128
"""The narrowest column of a recording's step: room for its widest button."""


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
    done: str
    error: str
    warning: str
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
    done="#1d7533",
    error="#ce0014",
    warning="#92400e",
    speakers=(
        "#6d28d9",
        "#b45309",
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
    done="#30d158",
    error="#ff716a",
    warning="#fbbf24",
    speakers=(
        "#c4a5ff",
        "#ffb86b",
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


def _variables(palette: Palette) -> str:
    speakers = " ".join(f"--ps-spk-{n}: {c};" for n, c in enumerate(palette.speakers))
    return (
        f"--ps-bg: {palette.bg}; --ps-surface: {palette.surface}; --ps-card: {palette.card}; "
        f"--ps-pop: {palette.pop}; --ps-text: {palette.text}; --ps-muted: {palette.muted}; "
        f"--ps-dim: {palette.dim}; --ps-accent: {palette.accent}; --ps-fill: {palette.fill}; "
        f"--ps-done: {palette.done}; --ps-error: {palette.error}; --ps-rec: {palette.error}; "
        f"--ps-warning: {palette.warning}; {speakers}"
    )


_LIGHT_ALPHAS = (
    "--ps-line: rgba(0,0,0,.09); --ps-line2: rgba(0,0,0,.2); --ps-seg: rgba(0,0,0,.055); "
    "--ps-on: #ffffff; --ps-hover: rgba(0,0,0,.045); --ps-sel: rgba(0,99,198,.1); "
    "--ps-recbg: rgba(206,0,20,.07); --ps-ping-r: rgba(206,0,20,.45); "
    "--ps-ping-b: rgba(0,99,198,.45);"
)
_DARK_ALPHAS = (
    "--ps-line: rgba(255,255,255,.08); --ps-line2: rgba(255,255,255,.2); "
    "--ps-seg: rgba(255,255,255,.075); --ps-on: rgba(255,255,255,.17); "
    "--ps-hover: rgba(255,255,255,.055); --ps-sel: rgba(71,161,255,.17); "
    "--ps-recbg: rgba(255,113,106,.13); --ps-ping-r: rgba(255,113,106,.6); "
    "--ps-ping-b: rgba(71,161,255,.6);"
)

_BASE = """
body { background: var(--ps-bg); color: var(--ps-text); font-size: 13px;
       font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
body.body--dark { color-scheme: dark; }  /* dark native scrollbars */
.nicegui-content.ps-root { padding: 0; gap: 0; }
/* Quasar's colour classes are `!important` inside a cascade layer, which nothing outside a layer
   can outrank: elements styled here are created with color=None, so they carry none. */
.ps-muted { color: var(--ps-muted); }
.ps-error { color: var(--ps-error); }
.ps-warning { color: var(--ps-warning); }
.ps-accent { color: var(--ps-accent); }
.ps-notice { color: var(--ps-warning); border: 1px solid currentColor; border-radius: 8px;
             padding: .5rem .75rem; font-size: 12px; }
.ps-label { font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
            color: var(--ps-muted); }
.ps-path { overflow-wrap: anywhere; }
.ps-link { cursor: pointer; }
.ps-link:hover, .ps-link:focus-visible { text-decoration: underline; }
.clock { font-variant-numeric: tabular-nums; }
.ps-splitter { height: 100vh; }
.ps-splitter > .q-splitter__separator { background: var(--ps-line); width: 1px; }
.ps-splitter > .q-splitter__separator:hover { background: var(--ps-accent); }
.ps-panel { background: var(--ps-surface); height: 100vh; display: flex; flex-direction: column;
            min-width: 0; }
.ps-panel-head { height: 52px; flex: none; display: flex; align-items: center; gap: 2px;
                 padding: 0 8px 0 18px; }
.ps-panel-title { font-size: 15px; font-weight: 700; letter-spacing: -.01em; }
.ps-panel-foot { flex: none; padding: 8px; border-top: 1px solid var(--ps-line); }
.ps-rail { display: flex; flex-direction: column; align-items: center; gap: 8px; height: 100%;
           padding: 11px 0 10px; }
.ps-main { height: 100vh; overflow-y: auto; min-width: 0; }
"""

_CONTROLS = """
.q-btn.ps-btn { min-height: 28px; height: 28px; padding: 0 12px; border-radius: 8px;
                font-size: 13px; font-weight: 600; text-transform: none; }
.q-btn.ps-btn .q-btn__content { gap: 6px; flex-wrap: nowrap; }
.q-btn.ps-quiet { background: var(--ps-seg); color: var(--ps-text); }
.q-btn.ps-filled { background: var(--ps-fill); color: #fff; }
.q-btn.ps-busy { background: var(--ps-sel); color: var(--ps-accent); }
.q-btn.ps-danger { background: var(--ps-seg); color: var(--ps-rec); }
.q-btn.ps-big { height: 44px; min-height: 44px; border-radius: 10px; font-size: 14px; }
.q-btn.ps-record { width: 100%; height: 52px; min-height: 52px; border-radius: 10px;
                   font-size: 15px; background: var(--ps-seg); color: var(--ps-text); }
.q-btn.ps-icon { width: 30px; height: 30px; min-height: 30px; min-width: 30px; padding: 0;
                 border-radius: 8px; color: var(--ps-muted); }
.q-btn.ps-icon:hover { color: var(--ps-text); }
.q-btn.ps-row { width: 100%; justify-content: flex-start; min-height: 34px; padding: 0 10px;
                border-radius: 8px; color: var(--ps-muted); font-weight: 500; font-size: 13px;
                text-transform: none; }
.q-btn.ps-row .q-btn__content { justify-content: flex-start; width: 100%; gap: 10px; }
.q-btn.ps-row.ps-on-view { background: var(--ps-sel); color: var(--ps-text); }
.q-btn.ps-record .q-icon { color: var(--ps-rec); }
.ps-dot-rec { width: 15px; height: 15px; border-radius: 50%; background: var(--ps-rec); }
.ps-dot-rec.stop { width: 13px; height: 13px; border-radius: 3px; }
.q-menu.ps-menu { padding: 5px; border-radius: 12px; background: var(--ps-pop);
                  border: 1px solid var(--ps-line); box-shadow: 0 14px 36px rgba(0,0,0,.35); }
.ps-menu .q-item { min-height: 30px; padding: 0 10px; border-radius: 6px; font-size: 13px; }
.ps-menu .q-item__section--side { padding-left: 16px; color: var(--ps-muted); font-size: 12px; }
.ps-menu .ps-label { padding: 6px 10px 4px; }
.ps-menu .q-separator { margin: 5px 8px; width: auto; background: var(--ps-line); }
.q-tooltip { background: var(--ps-pop); color: var(--ps-text); border: 1px solid var(--ps-line);
             border-radius: 8px; font-size: 12px; line-height: 1.45; max-width: 280px;
             box-shadow: 0 12px 30px rgba(0,0,0,.35); }
.ps-help { color: var(--ps-dim); cursor: help; font-size: 15px; }
.ps-help:hover { color: var(--ps-text); }
.ps-search .q-field__control { height: 30px; min-height: 30px; border-radius: 8px;
                               background: var(--ps-seg); }
.ps-search .q-field__control:before, .ps-search .q-field__control:after { border: none; }
.ps-search .q-field__native, .ps-search .q-field__marginal { height: 30px; min-height: 30px; }
.ps-field .q-field__control { border-radius: 8px; }
"""

_LISTS = """
.ps-run { display: flex; align-items: stretch; gap: 10px; width: 100%; padding: 8px 10px;
          border-radius: 8px; cursor: pointer; }
.ps-run:hover { background: var(--ps-hover); }
.ps-run.selected { background: var(--ps-sel); }
.ps-divided { align-self: stretch; margin: 8px -8px 0; padding: 12px 18px 4px;
              border-top: 1px solid var(--ps-line); }
.ps-run.live { background: var(--ps-recbg); }
.ps-run.live.selected { box-shadow: inset 0 0 0 1px var(--ps-rec); }
.ps-run-title { font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ps-run-sub { display: flex; align-items: center; gap: 5px; margin-top: 3px; font-size: 12px;
              color: var(--ps-muted); white-space: nowrap; }
.ps-run-figure { margin-left: auto; padding-left: 8px; font-variant-numeric: tabular-nums; }
.ps-mini { display: flex; align-items: center; flex: none; }
.ps-mini > i { width: 7px; height: 7px; border-radius: 50%; box-sizing: border-box; flex: none;
               border: 1.5px solid var(--ps-dim); }
.ps-mini > b { width: 5px; height: 1.5px; background: var(--ps-line2); flex: none; }
.ps-mini > b.done { background: var(--ps-done); }
.ps-mini > i.done { background: var(--ps-done); border: none; }
.ps-mini > i.failed { background: var(--ps-rec); border: none; }
.ps-mini > i.recording { background: var(--ps-rec); border: none;
                         animation: ps-ping-rs 1.4s ease-out infinite; }
.ps-mini > i.paused { background: var(--ps-muted); border: none; }
.ps-mini > i.running { border-color: var(--ps-accent);
                       animation: ps-ping-bs 1.4s ease-out infinite; }
.ps-device { display: block; width: 100%; margin-bottom: 4px; padding: 9px 10px 8px;
             border-radius: 8px; border: 1px solid transparent; cursor: pointer; }
.ps-device:hover { background: var(--ps-hover); }
.ps-device.selected { border-color: var(--ps-line); background: var(--ps-sel); }
.ps-device.lost { border: 1px dashed var(--ps-rec); }
.ps-run:focus-visible, .ps-device:focus-visible { outline: 2px solid var(--ps-accent);
                                                  outline-offset: 1px; }
.ps-check { flex: none; width: 15px; height: 15px; border-radius: 4px; display: flex;
            align-items: center; justify-content: center; color: #fff;
            border: 1.5px solid var(--ps-dim); font-size: 12px; }
.ps-device.selected .ps-check { background: var(--ps-fill); border: none; }
.ps-recording { padding: 14px; border-radius: 12px; background: var(--ps-recbg); }
.ps-live-dot { width: 11px; height: 11px; border-radius: 50%; background: var(--ps-rec);
               flex: none; animation: ps-ping-r 1.4s ease-out infinite; }
.ps-live-dot.still { background: var(--ps-muted); animation: none; }
"""

_DETAIL = """
.ps-title .q-field__native { font-size: 24px; font-weight: 700; letter-spacing: -.02em;
                             color: var(--ps-text); }
.ps-title .q-field__native::placeholder { color: var(--ps-text); opacity: 1; }
.ps-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; font-size: 12px;
           color: var(--ps-muted); }
.ps-meta > span { display: inline-flex; align-items: center; gap: 5px; }
.ps-card { background: var(--ps-card); border: 1px solid var(--ps-line); border-radius: 12px; }
.ps-card.failed { border-color: var(--ps-rec); }
.ps-step { min-width: 0; text-align: center; }
.ps-step > :last-child { margin-top: auto; }
.ps-step-line { display: flex; align-items: center; height: 18px; }
.ps-step-line > b { flex: 1; height: 2px; border-radius: 1px; background: var(--ps-line2); }
.ps-step-line > b.done { background: var(--ps-done); }
.ps-step-line > b.none { visibility: hidden; }
.ps-step-line > b:first-child { margin-right: 6px; }
.ps-step-line > b:last-child { margin-left: 6px; }
.ps-dot { width: 18px; height: 18px; border-radius: 50%; box-sizing: border-box; flex: none;
          display: flex; align-items: center; justify-content: center; color: var(--ps-bg);
          border: 1.5px solid var(--ps-dim); font-size: 12px; }
.ps-dot.done { background: var(--ps-done); border: none; }
.ps-dot.next { border: 2px solid var(--ps-accent);
               background: radial-gradient(circle, var(--ps-accent) 0 26%, transparent 32%); }
.ps-dot.running { border: 2px solid var(--ps-accent);
                  animation: ps-ping-b 1.4s ease-out infinite; }
.ps-dot.failed { background: var(--ps-rec); border: none; }
.ps-dot.recording { background: var(--ps-rec); border: none;
                    animation: ps-ping-r 1.4s ease-out infinite; }
.ps-dot.paused { background: var(--ps-muted); border: none; }
.ps-step-name { margin-top: 10px; font-size: 13px; font-weight: 600; }
.ps-step-name.pending, .ps-step-name.paused { color: var(--ps-muted); }
.ps-step-name.failed, .ps-step-name.recording { color: var(--ps-rec); }
.ps-step-name.running { color: var(--ps-accent); }
.ps-step-detail { margin-top: 2px; padding: 0 8px; font-size: 12px; color: var(--ps-muted);
                  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ps-step-detail > span { display: inline-flex; align-items: center; gap: 4px; }
.ps-progress { width: 64%; margin: 10px auto 0; height: 3px; border-radius: 2px;
               background: var(--ps-line2); }
.ps-progress > div { height: 100%; border-radius: 2px; background: var(--ps-accent); }
.ps-wave { flex: 1; min-width: 0; height: 26px; display: block; cursor: pointer; }
.ps-wave path { stroke-width: 2px; fill: none; vector-effect: non-scaling-stroke; }
.ps-wave .rest { stroke: var(--ps-dim); }
.ps-wave .played { stroke: var(--ps-text); }
.ps-lane { display: block; width: 100%; height: 32px; }
.ps-lane line { stroke: var(--ps-line2); stroke-width: 1px; }
.ps-lane path { stroke: var(--ps-accent); stroke-width: 2px; fill: none; }
.ps-lane.still path { stroke: var(--ps-dim); }
.ps-tabs { display: flex; align-items: center; gap: 24px; border-bottom: 1px solid var(--ps-line); }
.ps-tab { display: flex; align-items: center; height: 38px; font-size: 13px; font-weight: 600;
          margin-bottom: -1px; cursor: pointer; border-bottom: 2px solid transparent;
          color: var(--ps-muted); }
.ps-tab.on { border-bottom-color: var(--ps-text); color: var(--ps-text); }
.transcript { line-height: 1.55; max-width: 920px; padding-top: 10px; }
.transcript .utt { display: grid; grid-template-columns: 52px 80px 1fr; gap: 12px; padding: 7px 0;
                   font-size: 14px; }
.transcript .ts { font-size: 12px; color: var(--ps-muted); font-variant-numeric: tabular-nums;
                  padding-top: 2px; }
.transcript .spk { font-size: 12px; font-weight: 600; padding-top: 1px; }
@media (max-width: 640px) {
  .transcript .utt { grid-template-columns: 1fr; gap: 0; }
}
.summary { max-width: 760px; }
.summary h1, .summary h2, .summary h3 { font-size: 14px; font-weight: 600; margin: 22px 0 6px;
                                        line-height: 1.4; }
.summary p, .summary li { font-size: 14px; line-height: 1.62; }
.summary ul { margin: 0; padding-left: 18px; list-style: disc; }
"""

_SETTINGS = """
.ps-stages { display: grid; grid-template-columns: 26px minmax(0, 1fr); column-gap: 18px; }
.ps-stage-rail { display: flex; flex-direction: column; align-items: center; }
.ps-stage-rail > b { flex: 1; width: 2px; margin: 6px 0; background: var(--ps-line2); }
.ps-stage-number { width: 26px; height: 26px; border-radius: 50%; display: flex; flex: none;
                   align-items: center; justify-content: center; font-size: 12px;
                   font-weight: 700; background: var(--ps-fill); color: #fff; }
.ps-stage-name { margin-top: 3px; font-size: 15px; font-weight: 600; display: flex;
                 align-items: center; gap: 6px; }
.ps-group { margin-top: 10px; border-radius: 12px; background: var(--ps-card);
            border: 1px solid var(--ps-line); }
.ps-group > .ps-setting + .ps-setting { border-top: 1px solid var(--ps-line); }
.ps-setting { display: flex; align-items: center; gap: 12px; min-height: 46px; padding: 6px 14px;
              font-size: 13px; }
.ps-setting-sub { margin-top: 1px; font-size: 12px; color: var(--ps-muted); }
"""

_MOTION = """
@keyframes ps-ping-r { 0% { box-shadow: 0 0 0 0 var(--ps-ping-r); }
                       75%, 100% { box-shadow: 0 0 0 8px transparent; } }
@keyframes ps-ping-rs { 0% { box-shadow: 0 0 0 0 var(--ps-ping-r); }
                        75%, 100% { box-shadow: 0 0 0 4px transparent; } }
@keyframes ps-ping-b { 0% { box-shadow: 0 0 0 0 var(--ps-ping-b); }
                       75%, 100% { box-shadow: 0 0 0 8px transparent; } }
@keyframes ps-ping-bs { 0% { box-shadow: 0 0 0 0 var(--ps-ping-b); }
                        75%, 100% { box-shadow: 0 0 0 4px transparent; } }
"""


def _speaker_classes() -> str:
    return "\n".join(
        f".transcript .spk-{n} {{ color: var(--ps-spk-{n}); }}" for n in range(SPEAKER_COLOURS)
    )


def _step_columns() -> str:
    return (
        ".ps-steps { display: grid; grid-auto-flow: column; overflow-x: auto; "
        f"grid-auto-columns: minmax({STEP_NARROWEST}px, 1fr); }}"
    )


CSS = "\n".join(
    [
        f":root {{ {_variables(LIGHT)} {_LIGHT_ALPHAS} }}",
        f"body.body--dark {{ {_variables(DARK)} {_DARK_ALPHAS} }}",
        _BASE,
        _CONTROLS,
        _LISTS,
        _step_columns(),
        _DETAIL,
        _SETTINGS,
        _MOTION,
        _speaker_classes(),
    ]
)
