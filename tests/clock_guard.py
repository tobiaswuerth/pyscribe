"""The real clock, wrapped so that a test fails when PyScribe's code reads it (conftest.py).

conftest.py imports it before any module of PyScribe, so a clock that a module takes as it loads,
as a default, is the wrapped one too.
"""

import inspect
import sys
import time
from collections.abc import Callable

_CLOCKS = ("monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns", "time", "time_ns")
CLOCK_READS_THAT_BOUND_A_WAIT = {
    "pyscribe.storage.atomic.sweep_stale_temps": "compares file times with an hour ago",
    "pyscribe.jobs.table.JobTable.wait_while": "bounds a wait for the job queue",
    "pyscribe.summary.process_tree.Win32Jobs.end": "bounds the wait for a job's processes",
    "pyscribe.engine.process._Engine.next_event": "bounds the wait for the engine's next event",
    "pyscribe.engine.process._Engine.end": "bounds the wait for the engine to end",
    "pyscribe.audio.importer._has_picture": "PyAV reads it inside av.open",
    "pyscribe.engine.audio_io.probe": "PyAV reads it inside av.open",
    "pyscribe.engine.audio_io._stated_samples": "PyAV reads it inside av.open",
    "pyscribe.engine.audio_io.decoded_chunks": "PyAV reads it inside av.open and demux",
    "pyscribe.releases._body": "bounds the whole answer of PyPI",
    "pyscribe.summary.output.drained": "bounds the wait for a program's output",
}
clock_reads: set[str] = set()
GUARDED_CLOCKS: set[Callable[[], object]] = set()
LOADED_FIRST = sorted(name for name in sys.modules if name.partition(".")[0] == "pyscribe")


def _guarded(real: Callable[[], object]) -> Callable[[], object]:
    def read_clock() -> object:
        frame = inspect.currentframe()
        caller = frame.f_back if frame is not None else None
        if caller is not None:
            module = str(caller.f_globals.get("__name__", ""))
            site = f"{module}.{caller.f_code.co_qualname}"
            if module.startswith("pyscribe.") and site not in CLOCK_READS_THAT_BOUND_A_WAIT:
                clock_reads.add(f"{site} ({caller.f_code.co_filename}:{caller.f_lineno})")
        return real()

    GUARDED_CLOCKS.add(read_clock)
    return read_clock


for _clock in _CLOCKS:
    setattr(time, _clock, _guarded(getattr(time, _clock)))
