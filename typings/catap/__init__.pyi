# Minimal stubs for the parts of catap that PyScribe uses; catap installs on macOS only, but
# PyScribe's types are checked on every OS.
from collections.abc import Callable
from pathlib import Path

class AudioStreamFormat:
    sample_rate: float
    num_channels: int
    bits_per_sample: int
    @property
    def is_float(self) -> bool: ...

class AudioBuffer:
    data: bytes
    frame_count: int
    format: AudioStreamFormat

class RecordingSession:
    @property
    def is_recording(self) -> bool: ...
    @property
    def capture_failed(self) -> bool: ...
    def start(self) -> None: ...
    def close(self) -> None: ...

def record_device(
    device: str,
    output_path: str | Path | None = None,
    *,
    on_buffer: Callable[[AudioBuffer], None] | None = None,
) -> RecordingSession: ...
