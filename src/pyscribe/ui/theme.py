"""The look of the PyScribe window: colour tokens for light and dark mode, and component styles."""

CSS = """
:root {
  --ps-bg: #f6f7f9; --ps-surface: #ffffff; --ps-border: rgba(15, 23, 42, .09);
  --ps-text: #0f172a; --ps-muted: rgba(15, 23, 42, .58); --ps-hover: rgba(15, 23, 42, .045);
  --ps-selected: rgba(37, 99, 235, .09); --ps-accent: #2563eb; --ps-rec: #e11d48;
  --ps-pause: #f59e0b;
}
body.body--dark {
  --ps-bg: #111215; --ps-surface: #18191d; --ps-border: rgba(255, 255, 255, .08);
  --ps-text: #e7e9ee; --ps-muted: rgba(231, 233, 238, .6); --ps-hover: rgba(255, 255, 255, .05);
  --ps-selected: rgba(96, 165, 250, .14); --ps-accent: #60a5fa;
}
body { background: var(--ps-bg); color: var(--ps-text); }
body.body--dark { color-scheme: dark; }  /* dark native scrollbars */
.q-header.ps-header { background: var(--ps-surface); color: var(--ps-text);
                      border-bottom: 1px solid var(--ps-border); }
.q-drawer.ps-drawer, .ps-drawer .q-drawer__content { background: var(--ps-surface); }
.ps-muted { color: var(--ps-muted); }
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

.rec-dot { width: .6rem; height: .6rem; border-radius: 50%; background: var(--ps-rec); flex: none;
           animation: rec-pulse 1.2s ease-in-out infinite; }
.rec-dot.still { background: var(--ps-pause); animation: none; }
@keyframes rec-pulse { 0%, 100% { opacity: 1; } 50% { opacity: .25; } }
.clock { font-variant-numeric: tabular-nums;
         font-family: ui-monospace, Menlo, Consolas, monospace; }

.title-input .q-field__native { font-size: 1.5rem; font-weight: 650; letter-spacing: -.01em; }
.stat { display: inline-flex; align-items: center; gap: .35rem; padding: .2rem .6rem;
        border-radius: 999px; border: 1px solid var(--ps-border); font-size: .8rem;
        color: var(--ps-muted); }

.transcript { line-height: 1.55; }
.transcript .utt { display: grid; grid-template-columns: 4.6rem 7.5rem 1fr; gap: .25rem .75rem;
                   padding: .3rem 0; border-bottom: 1px solid var(--ps-border); }
.transcript .ts { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .78rem;
                  color: var(--ps-muted); padding-top: .15rem; }
.transcript .spk { font-size: .8rem; font-weight: 600; padding-top: .1rem; }
.transcript .spk-0 { color: #2563eb; } .transcript .spk-1 { color: #db2777; }
.transcript .spk-2 { color: #059669; } .transcript .spk-3 { color: #d97706; }
.transcript .spk-4 { color: #7c3aed; } .transcript .spk-5 { color: #0891b2; }
.transcript .spk-6 { color: #dc2626; } .transcript .spk-7 { color: #65a30d; }
@media (max-width: 640px) {
  .transcript .utt { grid-template-columns: 1fr; gap: 0; }
}
.summary h2 { font-size: 1rem; font-weight: 650; margin: .8rem 0 .3rem; }
.summary ul { margin: .2rem 0 .2rem 1.1rem; list-style: disc; }
"""
