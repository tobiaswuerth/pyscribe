from pyscribe.audio.owned import OwnedStream


class _StreamOfUnpluggedDevice:
    """PortAudio reports a host error when asked to stop a stream whose device is gone."""

    def __init__(self) -> None:
        self.closed = False

    def is_active(self) -> bool:
        return False

    def stop_stream(self) -> None:
        msg = "[Errno -9999] Unanticipated host error"
        raise OSError(msg)

    def close(self) -> None:
        self.closed = True


def test_closing_the_stream_of_an_unplugged_device_still_releases_it() -> None:
    native = _StreamOfUnpluggedDevice()
    released: list[bool] = []
    stream = OwnedStream(
        active=native.is_active,
        shut=(native.stop_stream, native.close),
        release=lambda: released.append(True),
    )

    stream.close()  # must not raise: stopping the recording has to finish
    stream.close()

    assert native.closed
    assert released == [True]  # released once, so the backend can rescan for devices again
    assert not stream.active


def test_an_open_stream_reports_what_the_device_says() -> None:
    states = [True]
    stream = OwnedStream(active=lambda: states[-1], shut=(), release=lambda: None)

    assert stream.active
    states.append(False)
    assert not stream.active
