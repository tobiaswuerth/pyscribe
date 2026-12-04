"""Speech recognition and diarization.

The model adapters (whisper, parakeet, diarize, runtime) import torch and friends; they are loaded
only inside the engine process, by dotted path (see `process`), so the app never imports them.

Importing the engine turns off onnxruntime's telemetry for this process and the engine processes
it starts, unless ORT_DISABLE_TELEMETRY is already set: on Linux, onnxruntime otherwise writes a
device id and a telemetry database into the user's cache.
"""

import os

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
