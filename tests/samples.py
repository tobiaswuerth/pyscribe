from datetime import datetime

from fakes import make_device

from pyscribe.domain.devices import DeviceKind

NOW = datetime(2026, 11, 26, 9, 30).astimezone()
MIC = make_device("Mic A", DeviceKind.INPUT, 1000)
SPEAKERS = make_device("Speakers B", DeviceKind.OUTPUT, 1000)
