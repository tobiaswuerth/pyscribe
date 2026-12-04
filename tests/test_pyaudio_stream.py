from pyscribe.audio.pyaudio_stream import PyAudioStream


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
    port_audio = _StreamOfUnpluggedDevice()
    released: list[bool] = []
    stream = PyAudioStream(port_audio, lambda: released.append(True))

    stream.close()  # must not raise: stopping the recording has to finish
    stream.close()

    assert port_audio.closed
    assert released == [True]  # released once, so PortAudio can rescan for devices again
    assert not stream.active
