import json
from collections.abc import Sequence

from pyscribe.domain.cuts import Cut

PRESS = "pyscribe-press"
MOVE = "pyscribe-move"
RELEASE = "pyscribe-release"
GRAB = "pyscribe-grab"
NUDGE = "pyscribe-nudge"
CLEAR = "pyscribe-clear"
ZOOM = "pyscribe-zoom"
SCROLL = "pyscribe-scroll"
NAV_PRESS = "pyscribe-nav-press"
NAV_MOVE = "pyscribe-nav-move"
FOLLOW = "pyscribe-follow"
EDITING = "psEditing"

_SCRIPT = """<script>
(() => {
  const send = (element, name, detail) => element.dispatchEvent(new CustomEvent(name, {detail}));
  const at = (element, x) => {
    const box = element.getBoundingClientRect();
    return Math.min(1, Math.max(0, (x - box.left) / box.width));
  };
  const tenths = (seconds) => {
    const t = Math.max(0, Math.floor(seconds * 10 + 1e-6));
    const s = Math.floor(t / 10), h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60);
    const ss = String(s % 60).padStart(2, '0');
    return (h ? `${h}:${String(m).padStart(2, '0')}` : `${m}`) + `:${ss}.${t % 10}`;
  };
  // A drag sends where the pointer is at most once a frame, and always where it was let go.
  const drag = (element, moved, released) => {
    let queued = null;
    const move = (e) => {
      if (queued === null) requestAnimationFrame(() => { moved(queued); queued = null; });
      queued = at(element, e.clientX);
    };
    const ends = ['pointerup', 'pointercancel'];
    const end = (e) => {
      document.removeEventListener('pointermove', move);
      ends.forEach((name) => document.removeEventListener(name, end));
      released(at(element, e.clientX));
    };
    document.addEventListener('pointermove', move);
    ends.forEach((name) => document.addEventListener(name, end));
  };
  document.addEventListener('pointerdown', (e) => {
    const lane = e.target.closest && e.target.closest('.ps-edit-lane');
    if (!lane || e.button !== 0) return;
    e.preventDefault();
    const handle = e.target.closest('.ps-handle');
    if (handle) {
      handle.focus();
      send(lane, 'GRAB', Number(handle.dataset.edge));
    } else {
      const slop = 4 / lane.getBoundingClientRect().width;
      send(lane, 'PRESS', [at(lane, e.clientX), e.shiftKey, slop]);
    }
    drag(lane, (f) => send(lane, 'MOVE', f), (f) => send(lane, 'RELEASE', f));
  });
  document.addEventListener('pointerdown', (e) => {
    const nav = e.target.closest && e.target.closest('.ps-edit-nav');
    if (!nav || e.button !== 0) return;
    e.preventDefault();
    const box = nav.querySelector('.ps-nav-window').getBoundingClientRect();
    const near = (x) => Math.abs(e.clientX - x) < 7;
    const inside = e.clientX > box.left && e.clientX < box.right;
    const how = near(box.left) ? 'start' : near(box.right) ? 'end' : inside ? 'pan' : 'draw';
    const from = at(nav, e.clientX);
    // Outside the window a drag draws a new one, and a click centres it there.
    let drawn = how !== 'draw';
    if (drawn) send(nav, 'NAV_PRESS', [how, from]);
    const moved = (f) => {
      if (!drawn && Math.abs(f - from) * nav.getBoundingClientRect().width < 4) return;
      if (!drawn) send(nav, 'NAV_PRESS', ['draw', from]);
      drawn = true;
      send(nav, 'NAV_MOVE', f);
    };
    drag(nav, moved, (f) => (drawn ? moved(f) : send(nav, 'NAV_PRESS', ['jump', from])));
  });
  document.addEventListener('pointermove', (e) => {
    const lane = e.target.closest && e.target.closest('.ps-edit-lane');
    document.querySelectorAll('.ps-edit-lane .ps-hover').forEach((line) => {
      line.style.display = lane && line.closest('.ps-edit-lane') === lane ? '' : 'none';
    });
    if (!lane) return;
    const f = at(lane, e.clientX), line = lane.querySelector('.ps-hover');
    line.style.left = `${100 * f}%`;
    const start = Number(lane.dataset.start), end = Number(lane.dataset.end);
    line.querySelector('span').textContent = tenths(start + f * (end - start));
  });
  document.addEventListener('dblclick', (e) => {
    const lane = e.target.closest && e.target.closest('.ps-edit-lane');
    if (lane) send(lane, 'CLEAR', null);
  });
  document.addEventListener('wheel', (e) => {
    const lane = e.target.closest && e.target.closest('.ps-edit-lane');
    if (!lane) return;
    e.preventDefault();
    const zoom = e.deltaY > 0 ? 1.25 : 0.8;
    if (e.ctrlKey || e.metaKey) send(lane, 'ZOOM', [zoom, at(lane, e.clientX)]);
    else send(lane, 'SCROLL', (e.deltaX || e.deltaY) / 800);
  }, {passive: false});
  document.addEventListener('keydown', (e) => {
    const handle = e.target.closest && e.target.closest('.ps-handle');
    if (!handle || (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight')) return;
    e.preventDefault();
    const by = (e.shiftKey ? 1 : 0.1) * (e.key === 'ArrowLeft' ? -1 : 1);
    send(handle.closest('.ps-edit-lane'), 'NUDGE', [Number(handle.dataset.edge), by]);
  });
  // A part to skip is jumped over, and a selection played over and over. The time is told four
  // times a second, so a part about to start is waited for, not overrun.
  const jump = (audio) => {
    const now = audio.currentTime;
    const cuts = JSON.parse(audio.dataset.cuts || '[]');
    const cut = cuts.find(([from, to]) => now >= from && now < to);
    if (cut) {
      audio.currentTime = cut[1];
      return;
    }
    const soon = cuts.find(([from]) => from > now && from - now < 0.3 * audio.playbackRate);
    if (soon && !audio.paused) {
      setTimeout(() => jump(audio), (soon[0] - now) / audio.playbackRate * 1000);
    }
  };
  document.addEventListener('timeupdate', (e) => {
    if (e.target.dataset && e.target.dataset.cuts) jump(e.target);
  }, true);
  // While an editor is open, its playhead, time and loop follow the audio every frame.
  let ticking = false;
  const tick = () => {
    const editor = document.querySelector('.ps-editor');
    if (!editor) {
      ticking = false;
      return;
    }
    const audio = editor.querySelector('audio'), lane = editor.querySelector('.ps-edit-lane');
    const now = audio.currentTime, start = Number(lane.dataset.start);
    const end = Number(lane.dataset.end), loop = JSON.parse(audio.dataset.loop || 'null');
    if (loop && !audio.paused && (now >= loop[1] || now < loop[0] - 0.25)) {
      audio.currentTime = loop[0];
    }
    const head = lane.querySelector('.ps-playhead'), f = (now - start) / (end - start);
    head.style.display = f >= 0 && f <= 1 ? '' : 'none';
    head.style.left = `${100 * f}%`;
    editor.querySelector('.ps-edit-time').textContent = tenths(now);
    if (!audio.paused && (now < start || now > end)) send(lane, 'FOLLOW', now);
    requestAnimationFrame(tick);
  };
  window.EDITING = () => {
    if (!ticking) {
      ticking = true;
      requestAnimationFrame(tick);
    }
  };
})();
</script>"""

WAVE_SCRIPT = (
    _SCRIPT.replace("'GRAB'", repr(GRAB))
    .replace("'PRESS'", repr(PRESS))
    .replace("'MOVE'", repr(MOVE))
    .replace("'RELEASE'", repr(RELEASE))
    .replace("'NAV_PRESS'", repr(NAV_PRESS))
    .replace("'NAV_MOVE'", repr(NAV_MOVE))
    .replace("'CLEAR'", repr(CLEAR))
    .replace("'ZOOM'", repr(ZOOM))
    .replace("'SCROLL'", repr(SCROLL))
    .replace("'NUDGE'", repr(NUDGE))
    .replace("'FOLLOW'", repr(FOLLOW))
    .replace("window.EDITING", f"window.{EDITING}")
)


def skipped_parts(cuts: Sequence[Cut]) -> str:
    return json.dumps([[cut.start_s, cut.end_s] for cut in cuts], separators=(",", ":"))
