"""Test doubles shared across test modules."""

import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pyscribe.audio.backend import Block, BlockCallback
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.engine.hub import Access, HuggingFace
from pyscribe.storage.settings import Settings
from pyscribe.summary.prompt import Notes, SummaryError


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def make_device(name: str, kind: DeviceKind = DeviceKind.INPUT, rate: int = 1000) -> AudioDevice:
    return AudioDevice(id=device_id(kind, name), name=name, kind=kind, sample_rate=rate, channels=1)


@dataclass
class FakeStream:
    device: AudioDevice
    on_block: BlockCallback
    active: bool = True
    closed: bool = False
    """Set by close() only; `active` also drops when a test unplugs the device."""

    def close(self) -> None:
        self.active = False
        self.closed = True

    def emit(self, seconds: float, at: float, value: float = 0.5) -> None:
        """Deliver a block of `seconds` audio whose last sample was captured at `at`."""
        frames = round(seconds * self.device.sample_rate)
        block: npt.NDArray[np.float32] = np.full(frames, value, dtype=np.float32)
        self.on_block(block, at)


@dataclass
class FakeBackend:
    devices: list[AudioDevice] = field(default_factory=list[AudioDevice])
    streams: dict[str, FakeStream] = field(default_factory=dict[str, FakeStream])
    """The most recently opened stream per device."""
    opened: list[FakeStream] = field(default_factory=list[FakeStream])
    fail_open: set[str] = field(default_factory=set[str])
    list_error: OSError | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    slow_open: threading.Event | None = None
    """Set to an event to make every open block until the test sets it, as a driver that takes
    seconds does."""
    opening: threading.Event = field(default_factory=threading.Event)
    """Set when an open has begun, so a test knows the call is inside the backend."""
    slow_list: threading.Event | None = None
    """Set to an event to make every listing block until the test sets it."""
    listing: threading.Event = field(default_factory=threading.Event)
    lists: int = 0
    """How often the devices were listed."""

    def list_devices(self) -> list[AudioDevice]:
        self.lists += 1
        if self.slow_list is not None:
            self.listing.set()
            assert self.slow_list.wait(10), "the test never let the listing finish"
        if self.list_error is not None:
            raise self.list_error
        return list(self.devices)

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> FakeStream:
        if self.slow_open is not None:
            self.opening.set()
            assert self.slow_open.wait(10), "the test never let the open finish"
        if device.id in self.fail_open:
            msg = f"Device {device.name} is busy"
            raise OSError(msg)
        stream = self.new_stream(device, on_block)
        with self.lock:
            self.streams[device.id] = stream
            self.opened.append(stream)
        return stream

    def new_stream(self, device: AudioDevice, on_block: BlockCallback) -> FakeStream:
        return FakeStream(device, on_block)

    def emit(self, device_id: str, seconds: float, at: float, value: float = 0.5) -> None:
        """Deliver audio to every open stream of a device (monitor and recorder alike)."""
        for stream in [s for s in self.opened if s.device.id == device_id and s.active]:
            stream.emit(seconds, at=at, value=value)


class FullDiskWriter:
    """Stands in for a track's audio file once the drive is full."""

    def write(self, data: Block) -> None:
        del data
        msg = "No space left on device"
        raise OSError(msg)

    def close(self) -> None:
        msg = "No space left on device"
        raise OSError(msg)


@contextmanager
def frequent_thread_switches() -> Iterator[None]:
    """Switch threads as often as possible, so stress tests hit narrow race windows."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


WAIT_S = 20.0
"""The longest a test waits for one thing. Shorter than the time pytest-timeout gives a test, so a
hang fails as an assertion that names what was awaited: on Windows the timeout itself ends the
whole xdist worker, and CI shows only "worker crashed" (test_repo_hygiene.py checks this)."""


def wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        threading.Event().wait(0.01)
    msg = "condition not met before timeout"
    raise AssertionError(msg)


@contextmanager
def threads_end(timeout: float = 10.0) -> Iterator[None]:
    """Fail unless every thread started in the block ends within `timeout` after it.

    Work a test leaves running goes on into later tests, and what it covers depends on timing.
    """
    before = set(threading.enumerate())
    yield
    deadline = time.monotonic() + timeout
    for thread in set(threading.enumerate()) - before:
        thread.join(max(0.0, deadline - time.monotonic()))
        assert not thread.is_alive(), f"{thread.name} still runs after the test"


def returns_within(function: Callable[[], object], seconds: float = 2.0) -> bool:
    """Whether `function` completes in time: a call stuck behind a lock or an open does not."""
    thread = threading.Thread(target=function, daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive()


@dataclass
class FakeSummarizer:
    notes: Notes = field(default_factory=lambda: Notes("Plan für Q1", "## Summary\n\nÜbersicht."))
    error: str | None = None
    calls: list[tuple[str, SummaryChoice, str]] = field(
        default_factory=list[tuple[str, SummaryChoice, str]]
    )
    hold: threading.Event | None = None
    """When given, each summary waits for it, as a slow Claude would; `started` says it began."""
    started: threading.Event = field(default_factory=threading.Event)

    def summarize(self, transcript: str, choice: SummaryChoice, *, language: str) -> Notes:
        self.calls.append((transcript, choice, language))
        self.started.set()
        if self.hold is not None:
            assert self.hold.wait(timeout=WAIT_S)
        if self.error is not None:
            raise SummaryError(self.error)
        return self.notes


HUB_LOGIN = "hf_fixture"
"""A made-up Hugging Face token."""


@dataclass
class FakeHub:
    """Hugging Face without the network: a token, an access answer, and cached files."""

    token: str | None = HUB_LOGIN
    access: Access = Access.GRANTED
    cached: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])
    stored: list[str] = field(default_factory=list[str])

    def hub(self, models_root: Path) -> HuggingFace:
        def store(token: str) -> None:
            self.stored.append(token)
            self.token = token

        return HuggingFace(
            check_access=lambda _token: self.access,
            store_token=store,
            token=lambda: self.token,
            cached=lambda repo, name: (repo, name) in self.cached,
            models_root=models_root,
        )


def read_only_settings(settings: Settings) -> None:
    """Stands in for saving settings to a file that cannot be written."""
    del settings
    msg = "settings.json is read-only"
    raise PermissionError(msg)


@dataclass
class FakeJobs:
    """Holds a summarizer's processes as job objects would, without Windows: by its pid."""

    creation_flags: int = 0
    new_session: bool = False
    started: list[int] = field(default_factory=list[int])
    ended: list[int] = field(default_factory=list[int])
    refuse: bool = False
    """Fail to make a job, as Windows may."""

    def start(self, pid: int) -> int:
        if self.refuse:
            msg = "Windows could not make a job for the summarizer's process (error 5)."
            raise OSError(msg)
        self.started.append(pid)
        return pid

    def end(self, job: int) -> None:
        self.ended.append(job)
