from fakes import FakeBackend, make_device

from pyscribe.audio.split import SplitBackend
from pyscribe.domain.devices import DeviceKind

MIC = make_device("Mic A", DeviceKind.INPUT)
SPEAKERS = make_device("Speakers B", DeviceKind.OUTPUT)


def test_microphones_and_speakers_come_from_their_own_backend() -> None:
    # Each API also reports the other kind (as PortAudio lists outputs); only its own kind counts.
    inputs = FakeBackend(devices=[MIC, make_device("Speakers B", DeviceKind.OUTPUT)])
    outputs = FakeBackend(devices=[make_device("Mic A", DeviceKind.INPUT), SPEAKERS])
    backend = SplitBackend(inputs=inputs, outputs=outputs)

    assert backend.list_devices() == [MIC, SPEAKERS]
    backend.open_stream(MIC, lambda _b, _t: None)
    backend.open_stream(SPEAKERS, lambda _b, _t: None)

    assert [s.device for s in inputs.opened] == [MIC]
    assert [s.device for s in outputs.opened] == [SPEAKERS]
