import os

MODEL_ID = "jinaai/jina-embeddings-v2-base-code"
MIN_TOKENS = 40
DUP_THRESHOLD = 0.85
TOP_K = 20
INDEX_DIR = "artifacts"


def _autodetect_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


DEVICE: str = os.environ.get("DEVICE", _autodetect_device())
