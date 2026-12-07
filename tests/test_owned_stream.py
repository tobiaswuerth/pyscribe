import pytest

from pyscribe.audio.owned import OwnedStream


class _StreamOfUnpluggedDevice:
    """PortAudio reports a host error when asked to stop a stream whose device is gone."""

    def __init__(self) -> None:
        self.closes = 0

    def is_active(self) -> bool:
        return False

    def stop_stream(self) -> None:
        msg = "[Errno -9999] Unanticipated host error"
        raise OSError(msg)

    def close(self) -> None:
        self.closes += 1


def test_closing_the_stream_of_an_unplugged_device_still_closes_it_once() -> None:
    native = _StreamOfUnpluggedDevice()
    stream = OwnedStream(active=native.is_active, shut=(native.stop_stream, native.close))

    stream.close()  # must not raise: stopping the recording has to finish
    stream.close()

    assert native.closes == 1  # PyAudio fails on a stream closed twice
    assert not stream.active


def test_an_open_stream_reports_what_the_device_says() -> None:
    states = [True]
    stream = OwnedStream(active=lambda: states[-1], shut=())

    assert stream.active
    states.append(False)
    assert not stream.active


def test_a_stream_whose_library_fails_otherwise_still_closes_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    closes: list[bool] = []

    def stop() -> None:
        msg = "PortAudio not initialized"
        raise RuntimeError(msg)

    stream = OwnedStream(active=lambda: True, shut=(stop, lambda: closes.append(True)))

    stream.close()

    assert closes == [True]
    assert "did not shut cleanly" in caplog.text
