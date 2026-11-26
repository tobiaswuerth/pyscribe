"""Speech recognition and diarization.

The model adapters (whisper, parakeet, diarize, runtime) import torch and friends; they are loaded
only inside the engine process, by dotted path (see `process`), so the app never imports them.
"""
