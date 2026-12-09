"""Names vulture cannot see used, each with the place that uses them by reference.

Reading an attribute of a mock marks that name as used, which is all vulture looks for. A new
entry needs a reason here; dead code under any other name is still reported.
"""

from unittest.mock import MagicMock

mock = MagicMock()

_ = (
    # Engine targets of the process tests, imported by dotted path inside the spawned child.
    mock.say_device,
    mock.boom,
    mock.hang,
    mock.die,
    # Read by pytest from tests/conftest.py by name.
    mock.collect_ignore,
    # Attributes of other libraries' objects that the tests assign.
    mock.exitstatus,
    mock.event_hooks,
    # Keys of the pyproject.toml tables in tests/repo_files.py, which the tests read as strings.
    mock.fail_under,
    mock.precision,
    mock.ancestors,
    mock.protected_modules,
    mock.allowed_importers,
    mock.ini_options,
    mock.importlinter,
)
