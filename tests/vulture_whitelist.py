"""Reading an attribute of a mock marks that name as used, which is all vulture looks for."""

from unittest.mock import MagicMock

mock = MagicMock()

_ = (
    # Engine targets of the process tests, imported by dotted path inside the spawned child.
    mock.say_device,
    mock.boom,
    mock.hang,
    mock.die,
    mock.fails_on_the_apple_gpu,
    mock.keep_unstorable_words,
    mock.recognize_then_fail,
    mock.say_recognized,
    mock.log_then_echo,
    mock.log_from_threads,
    # Read by pytest from tests/conftest.py by name.
    mock.collect_ignore,
    # Methods of a fake stream that io.BufferedReader calls.
    mock.readinto,
    # Attributes of other libraries' objects that the tests assign.
    mock.exitstatus,
    mock.event_hooks,
    mock.tempdir,
    # Keys of the pyproject.toml tables in tests/repo_files.py, which the tests read as strings.
    mock.fail_under,
    mock.precision,
    mock.ancestors,
    mock.protected_modules,
    mock.allowed_importers,
    mock.ini_options,
    mock.importlinter,
)
