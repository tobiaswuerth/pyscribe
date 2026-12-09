"""Names of the code beside the tests that vulture cannot see used: a framework uses them.

The second vulture run (`nox -s lint`) reads the code without the tests and this file only, so a
name only the tests use is reported. A new entry needs the place that uses it by reference.
"""

from unittest.mock import MagicMock

mock = MagicMock()

_ = (
    # Audio adapters loaded per OS by dotted path in pyscribe.audio.platform.ADAPTERS.
    mock.MacBackend,
    mock.PulseBackend,
    mock.WasapiBackend,
    # nox reads its options from the noxfile.
    mock.default_venv_backend,
    mock.error_on_missing_interpreters,
    mock.stop_on_first_error,
    # uvicorn's server stops when the smoke script sets this.
    mock.should_exit,
)
