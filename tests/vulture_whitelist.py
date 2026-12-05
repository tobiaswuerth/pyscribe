"""Names vulture cannot see used, each with the place that uses them by reference.

Reading an attribute of a mock marks that name as used, which is all vulture looks for. A new
entry needs a reason here; dead code under any other name is still reported.
"""

from unittest.mock import MagicMock

mock = MagicMock()

_ = (
    # Audio adapters loaded per OS by dotted path in pyscribe.audio.platform.ADAPTERS.
    mock.MacBackend,
    mock.PulseBackend,
    mock.WasapiBackend,
    # Engine targets of the process tests, imported by dotted path inside the spawned child.
    mock.say_device,
    mock.boom,
    mock.hang,
    mock.die,
    # Read by pytest from tests/conftest.py by name.
    mock.collect_ignore,
    # Attributes of other libraries' objects that the tests and the smoke script assign.
    mock.should_exit,
    mock.exitstatus,
    mock.event_hooks,
)
