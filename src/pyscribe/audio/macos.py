from pyscribe.audio.coretap import CoreAudioTapBackend
from pyscribe.audio.portaudio import PortAudioBackend
from pyscribe.audio.split import SplitBackend


class MacBackend(SplitBackend):
    def __init__(self) -> None:
        super().__init__(inputs=PortAudioBackend(), outputs=CoreAudioTapBackend())
