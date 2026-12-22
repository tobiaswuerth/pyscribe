"""End-to-end smoke test with real devices, models and HTTP, and the app's user flows.

The `flows`, `several`, `recorded` and `edited` steps drive the app's controller as the window
does: import a file or record, transcribe, rename, summarize (with tests/fake_claude.py in place of
Claude), check the counts the list shows, save the note into a notes folder, archive, delete the
audio and the entry, and do the same to two recordings at once; leave a part out, transcribe with
another model than the one set, summarize automatically, keep the user's own notes, save the audio
and delete it by the rule. Not covered here: Hugging Face connect (it needs the owner's token),
window mode and the page itself (tests/test_ui*.py drive those).

    uv run nox -s smoke                    # needs a CUDA GPU and audio devices
    uv run nox -s smoke -- --skip gpu cpu  # skip steps by name (see STEPS)

Recordings go to a temporary folder that is deleted afterwards. The first run downloads the
models and the German and English FLEURS clips (about 9 GB in total).
"""

import argparse
import logging
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from smoke_edits import step_edited
from smoke_engine import (
    step_abort,
    step_cpu,
    step_devices,
    step_english,
    step_gpu,
    step_recording,
    step_remote,
)
from smoke_flows import step_app, step_flows, step_recorded, step_several
from smoke_support import REAL, Outside, Smoke

logger = logging.getLogger("smoke")


STEPS: dict[str, tuple[str, Callable[[Smoke], None]]] = {
    "devices": ("list microphones and speakers", step_devices),
    "recording": ("record mic + loopback, pause, resume, stop", step_recording),
    "gpu": ("transcribe and separate speakers on the GPU", step_gpu),
    "abort": ("abort a running GPU transcription", step_abort),
    "cpu": ("transcribe and separate speakers on the CPU", step_cpu),
    "english": ("transcribe English on the GPU and the CPU", step_english),
    "remote": ("transcribe on a remote worker over HTTP", step_remote),
    "flows": ("import, auto-transcribe, rename, summarize, save, delete", step_flows),
    "several": ("transcribe, save, archive and delete two recordings together", step_several),
    "recorded": ("record, stop and auto-transcribe via the controller", step_recorded),
    "edited": ("leave a part out, summarize automatically, save and drop audio", step_edited),
    "app": ("start the app, serve the page, refuse a second instance", step_app),
}


def removal_failure(root: Path) -> str | None:
    try:
        shutil.rmtree(root)
    except OSError as error:
        return f"could not remove {root}: {error}"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    steps: Mapping[str, tuple[str, Callable[[Smoke], None]]] = STEPS,
    outside: Outside = REAL,
    remove: Callable[[Path], str | None] = removal_failure,
) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--skip", nargs="*", choices=list(steps), default=[])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    root = Path(tempfile.mkdtemp(prefix="pyscribe-smoke-"))
    failed = []
    try:
        smoke = Smoke(root, outside)
        try:
            for name, (description, run_step) in steps.items():
                if name in args.skip:
                    print(f"SKIP  {name:9} {description}")
                    continue
                started = time.perf_counter()
                try:
                    run_step(smoke)
                except Exception:
                    logger.exception("step %s failed", name)
                    failed.append(name)
                    print(f"FAIL  {name:9} {description}")
                else:
                    print(f"PASS  {name:9} {description} ({time.perf_counter() - started:.1f} s)")
        finally:
            smoke.jobs.shutdown()
            smoke.engine.close()
            smoke.folder_lock.close()
    finally:
        if problem := remove(root):
            print(f"FAIL  cleanup   {problem}")
            failed.append("cleanup")
    if failed:
        print("Failed steps:", ", ".join(failed))
        sys.exit(1)
    print("All smoke steps passed.")


if __name__ == "__main__":
    main()
