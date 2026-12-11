"""Download what the `models` tests load, so that the tests run within the usual test timeout.

`nox -s models` and `nox -s highest` run this first, with HF_HOME set to the same cache folder
the tests then read (see PYSCRIBE_TEST_MODELS_CACHE in tests/conftest.py).
"""

import huggingface_hub
import onnx_asr
from test_real_models import COMMUNITY_EMBEDDING, PARAKEET, TINY_CHECKPOINT, TINY_WHISPER


def main() -> None:
    huggingface_hub.snapshot_download(TINY_WHISPER.source)
    huggingface_hub.snapshot_download(TINY_CHECKPOINT)
    huggingface_hub.snapshot_download(COMMUNITY_EMBEDDING)
    onnx_asr.load_model(PARAKEET.source, quantization="int8")


if __name__ == "__main__":
    main()
