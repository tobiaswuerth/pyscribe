"""Compare speech models on FLEURS clips: word error rate and speed.

    uv run nox -s bench                                     # German presets on the GPU
    uv run nox -s bench -- --language en                    # English presets
    uv run nox -s bench -- --presets parakeet-cpu --device cpu --clips 50

Results are printed and written to .bench/results/<language>-<preset>-<device>.json (git-ignored).
"""

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import jiwer
from fleurs import ROOT, Clip, clips, normalise

from pyscribe.domain.transcription import LANGUAGES, PRESETS, ModelPreset, preset
from pyscribe.engine.api import Report
from pyscribe.engine.audio_io import SAMPLE_RATE, decode_mono_16k
from pyscribe.engine.hardware import Processor
from pyscribe.engine.pipeline import Recognizer
from pyscribe.engine.runtime import load_recognizer


def _clip_count(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        msg = "must be a whole number of at least 1"
        raise argparse.ArgumentTypeError(msg)
    return int(text)


def main(
    argv: Sequence[str] | None = None,
    *,
    fetch_clips: Callable[[str, int], list[Clip]] = clips,
    load: Callable[[ModelPreset, Processor, Report], Recognizer] = load_recognizer,
    results: Path = ROOT / "results",
    clock: Callable[[], float] = time.perf_counter,
) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--language", choices=list(LANGUAGES), default="de")
    parser.add_argument(
        "--presets",
        nargs="+",
        choices=[p.id for p in PRESETS],
        help="default: every preset for the language",
    )
    parser.add_argument("--device", choices=[p.value for p in Processor], default="cuda")
    parser.add_argument("--clips", type=_clip_count, default=100)
    args = parser.parse_args(argv)
    device = Processor(args.device)
    language = args.language
    fitting = [p.id for p in PRESETS if language in p.languages]
    presets = args.presets or fitting
    if unfit := [preset_id for preset_id in presets if preset_id not in fitting]:
        parser.error(f"argument --presets: {', '.join(unfit)} cannot transcribe {language}")
    data = [(decode_mono_16k(c.path), c.text) for c in fetch_clips(language, args.clips)]
    audio_s = sum(len(a) for a, _ in data) / SAMPLE_RATE
    results.mkdir(parents=True, exist_ok=True)
    for preset_id in presets:
        recognizer = load(preset(preset_id), device, lambda *_: None)
        recognizer.transcribe(data[0][0], language, lambda _f: None)
        started = clock()
        hyps = [
            " ".join(w.text for w in recognizer.transcribe(a, language, lambda _f: None))
            for a, _ in data
        ]
        wall = clock() - started
        wer = jiwer.wer([normalise(r) for _, r in data], [normalise(h) for h in hyps])
        line = {
            "language": language,
            "preset": preset_id,
            "device": device.value,
            "clips": len(data),
            "wer": round(wer, 4),
            "rtfx": round(audio_s / wall, 1),
        }
        print(json.dumps(line))
        (results / f"{language}-{preset_id}-{device.value}.json").write_text(
            json.dumps({**line, "hyps": hyps}, ensure_ascii=False, indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
