"""The second vulture run (`nox -s lint`) reads the code without the tests and this file only.

A name only the tests use is therefore reported.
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
    # torch reads them, and pyannote checks them before it runs.
    mock.allow_tf32,
    # Keyword parameters of the libraries the engine is handed, named as the libraries name them.
    mock.batch_size,
    mock.compute_type,
    mock.to_cpu,
    mock.load_as_float16,
    mock.providers,
    mock.quantization,
    mock.word_timestamps,
    mock.output_dir,
    mock.save_directory,
    mock.json_file_path,
    mock.allow_patterns,
    mock.repo_id,
    mock.repo_type,
    mock.local_dir,
    mock.tqdm_class,
    # tqdm reads it from the bar class PyScribe hands to huggingface_hub.
    mock.monitor_interval,
    # The class of the pipeline pyannote loads, given its subclass in pyscribe.engine.diarize.
    mock.__class__,
    mock.__call__,
    # Kept with the recognized words and compared as a whole with the audio as it is now.
    mock.modified_ns,
    # Options of NiceGUI's ui.run, passed by keyword.
    mock.window_size,
    mock.dark,
    mock.show_welcome_message,
    mock.favicon,
)
