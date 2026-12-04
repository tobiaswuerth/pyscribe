"""One backend from two: microphones through one audio API, speakers through another."""

from pyscribe.audio.backend import AudioBackend, BlockCallback, InputStream
from pyscribe.domain.devices import AudioDevice, DeviceKind


class SplitBackend:
    def __init__(self, *, inputs: AudioBackend, outputs: AudioBackend) -> None:
        self._inputs = inputs
        self._outputs = outputs

    def list_devices(self) -> list[AudioDevice]:
        inputs = [d for d in self._inputs.list_devices() if d.kind is DeviceKind.INPUT]
        outputs = [d for d in self._outputs.list_devices() if d.kind is DeviceKind.OUTPUT]
        return inputs + outputs

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> InputStream:
        backend = self._inputs if device.kind is DeviceKind.INPUT else self._outputs
        return backend.open_stream(device, on_block)
