"""Speech recognition and diarization.

The model adapters (whisper, parakeet, diarize, runtime) import torch and friends; they are loaded
only inside the engine process, by dotted path (see `process`), so the app never imports them.

Importing the engine turns off telemetry for this process and the engine processes it starts,
unless the variable is already set: on Linux, onnxruntime otherwise writes a device id and a
telemetry database into the user's cache, and pyannote reports every diarization (duration,
speaker settings, a session id) to its server.
"""

import os

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
