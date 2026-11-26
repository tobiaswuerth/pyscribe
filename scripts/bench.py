"""Compare speech models on German FLEURS clips: word error rate and speed.

    uv run poe bench                                  # all presets on the GPU, 100 clips
    uv run poe bench --presets parakeet-cpu --device cpu --clips 50

Results are printed and written to .bench/results/<preset>-<device>.json (git-ignored).
"""

import argparse
import json
import time

import jiwer
from fleurs import ROOT, clips, normalise

from pyscribe.domain.transcription import PRESETS, ComputeDevice, preset
from pyscribe.engine.audio_io import SAMPLE_RATE, decode_mono_16k
from pyscribe.engine.runtime import load_recognizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", nargs="+", default=[p.id for p in PRESETS])
    parser.add_argument("--device", choices=[d.value for d in ComputeDevice], default="cuda")
    parser.add_argument("--clips", type=int, default=100)
    args = parser.parse_args()
    device = ComputeDevice(args.device)
    data = [(decode_mono_16k(c.path), c.text) for c in clips(args.clips)]
    audio_s = sum(len(a) for a, _ in data) / SAMPLE_RATE
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    for preset_id in args.presets:
        recognizer = load_recognizer(preset(preset_id), device, lambda _s, _f: None)
        recognizer.transcribe(data[0][0], "de", lambda _f: None)  # warm-up
        started = time.perf_counter()
        hyps = [
            " ".join(w.text for w in recognizer.transcribe(a, "de", lambda _f: None))
            for a, _ in data
        ]
        wall = time.perf_counter() - started
        wer = jiwer.wer([normalise(r) for _, r in data], [normalise(h) for h in hyps])
        line = {
            "preset": preset_id,
            "device": device.value,
            "clips": len(data),
            "wer": round(wer, 4),
            "rtfx": round(audio_s / wall, 1),
        }
        print(json.dumps(line))
        (out / f"{preset_id}-{device.value}.json").write_text(
            json.dumps({**line, "hyps": hyps}, ensure_ascii=False, indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
