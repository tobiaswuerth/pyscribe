import json
from functools import partial

from nicegui import ui
from nicegui.events import GenericEventArguments

from pyscribe.domain.cuts import Cut, within
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.view.elements import text_button
from pyscribe.ui.view.window import Window

SELECT_EVENT = "pyscribe-select"
CUT_SCRIPT = """<script>
(() => {
  // A drag across a wave marks a part of the recording; the audio jumps over the parts cut.
  document.addEventListener('pointerdown', (down) => {
    const wave = down.target.closest && down.target.closest('.ps-wave');
    if (!wave || down.button !== 0) return;
    delete wave.dataset.dragged;
    const box = wave.getBoundingClientRect();
    const at = (x) => Math.min(1, Math.max(0, (x - box.left) / box.width));
    const start = at(down.clientX);
    let end = start;
    let mark = wave.querySelector('.selection');
    if (!mark) {
      mark = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      mark.setAttribute('class', 'selection');
      mark.setAttribute('y', '0');
      mark.setAttribute('height', wave.viewBox.baseVal.height);
      wave.appendChild(mark);
    }
    const columns = wave.viewBox.baseVal.width;
    const move = (moved) => {
      end = at(moved.clientX);
      mark.setAttribute('x', Math.min(start, end) * columns);
      mark.setAttribute('width', Math.abs(end - start) * columns);
    };
    const up = () => {
      document.removeEventListener('pointermove', move);
      document.removeEventListener('pointerup', up);
      if (Math.abs(end - start) * box.width < 4) {
        mark.setAttribute('width', 0);
        return;
      }
      wave.dataset.dragged = '1';
      const span = [Math.min(start, end), Math.max(start, end)];
      wave.dispatchEvent(new CustomEvent('SELECT_EVENT', {detail: span}));
    };
    document.addEventListener('pointermove', move);
    document.addEventListener('pointerup', up);
  });
  // The time is told four times a second: a cut about to start is waited for, not overrun.
  const skip = (audio) => {
    const now = audio.currentTime;
    const cuts = JSON.parse(audio.dataset.cuts);
    const cut = cuts.find(([from, to]) => now >= from && now < to);
    if (cut) {
      audio.currentTime = cut[1];
      return;
    }
    const soon = cuts.find(([from]) => from > now && from - now < 0.3 * audio.playbackRate);
    if (soon && !audio.paused) {
      setTimeout(() => skip(audio), (soon[0] - now) / audio.playbackRate * 1000);
    }
  };
  document.addEventListener('timeupdate', (event) => {
    if (event.target.dataset && event.target.dataset.cuts) skip(event.target);
  }, true);
})();
</script>""".replace("SELECT_EVENT", SELECT_EVENT)
SEEK_UNLESS_DRAGGED = """(e) => {
  const wave = e.currentTarget;
  if (wave.dataset.dragged) {
    delete wave.dataset.dragged;
    return;
  }
  emit(e.offsetX / wave.getBoundingClientRect().width);
}"""
"""A drag across the wave ends in a click, which would play from its end."""


def _listed(cuts: tuple[Cut, ...]) -> str:
    return json.dumps([[cut.start_s, cut.end_s] for cut in cuts], separators=(",", ":"))


def _span(args: object) -> tuple[float, float] | None:
    if not isinstance(args, list):
        return None
    try:
        start, end = sorted(min(1.0, max(0.0, float(part))) for part in args)
    except (TypeError, ValueError):  # not two numbers
        return None
    return start, end


class PartCuts:
    """Parts of a recording marked on its wave, and those cut away."""

    def __init__(self, w: Window, run_id: str, duration_s: float, cuts: tuple[Cut, ...]) -> None:
        self._w = w
        self._run_id = run_id
        self._duration_s = duration_s
        self._cuts = cuts
        self._marked: tuple[float, float] | None = None
        self._wave: ui.element | None = None
        self._audio: ui.audio | None = None

    @ui.refreshable_method
    def shade(self) -> None:
        for cut in within(self._cuts, self._duration_s):
            x = 100 * cut.start_s / self._duration_s
            width = 100 * (cut.end_s - cut.start_s) / self._duration_s
            ui.element("rect").classes("cut").props(
                f'x="{x:g}%" y="0" width="{width:g}%" height="100%"'
            )

    def follow(self, wave: ui.element, audio: ui.audio) -> None:
        self._wave, self._audio = wave, audio
        wave.on(SELECT_EVENT, self.mark, js_handler="(e) => emit(e.detail)")
        audio.props(f'data-cuts="{_listed(self._cuts)}"')

    def show(self, cuts: tuple[Cut, ...]) -> None:
        if cuts == self._cuts:
            return
        self._cuts = cuts
        if self._audio is not None:
            self._audio.props(f'data-cuts="{_listed(cuts)}"')
        _ = self.shade.refresh()
        self.keep()

    def mark(self, event: GenericEventArguments) -> None:
        span = _span(event.args)
        if span is not None:
            self._marked = (span[0] * self._duration_s, span[1] * self._duration_s)
            _ = self.bar.refresh()

    @ui.refreshable_method
    def bar(self) -> None:
        run_id = self._run_id
        if self._marked is not None:
            start, end = self._marked
            with ui.row().classes("items-center gap-2 pt-2"):
                ui.label(f"{format_duration(start)} \u2013 {format_duration(end)}").classes(
                    "text-xs"
                )
                text_button("Cut", self.cut).mark(f"cut:{run_id}")
                text_button("Keep", self.keep).mark(f"keep:{run_id}")
        for number, cut in enumerate(self._cuts):
            with ui.row().classes("items-center gap-2 pt-1"):
                span = f"{format_duration(cut.start_s)} \u2013 {format_duration(cut.end_s)}"
                ui.label(f"{span} cut").classes("text-xs ps-muted")
                restore = partial(self.restore, cut)
                text_button("Restore", restore).mark(f"restore:{run_id}:{number}")

    def cut(self) -> None:
        if self._marked is not None:
            start, end = self._marked
            self._w.feedback.guard(lambda: self._w.c.cuts.cut(self._run_id, start, end))

    def keep(self) -> None:
        self._marked = None
        if self._wave is not None:
            wave = self._wave.id
            js = f"getHtmlElement({wave}).querySelector('.selection')?.setAttribute('width', 0)"
            _ = self._wave.client.run_javascript(js)
        _ = self.bar.refresh()

    def restore(self, cut: Cut) -> None:
        middle = (cut.start_s + cut.end_s) / 2
        self._w.feedback.guard(lambda: self._w.c.cuts.restore(self._run_id, middle))
