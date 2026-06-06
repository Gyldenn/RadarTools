"""CodeEncoder — wraps a SentenceTransformer model (Jina by default) and
produces L2-normalised float32 embeddings.

Device priority when `device` is None: cuda → mps → cpu.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def _autodetect_device() -> str:
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class CodeEncoder:
    """Loads a SentenceTransformer model and encodes text/code to L2-normalised vectors."""

    def __init__(self, model_id: str | None = None, device: str | None = None) -> None:
        """
        Args:
            model_id: HuggingFace model identifier. Defaults to config.MODEL_ID.
            device:   "cuda", "mps", or "cpu". Auto-detected (cuda→mps→cpu) if None.
        """
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        if model_id is None:
            from config import MODEL_ID  # noqa: PLC0415
            model_id = MODEL_ID

        if device is None:
            device = _autodetect_device()

        self.model_id = model_id
        self.device = device
        log.info("Loading model %s on device=%s …", model_id, device)
        self._model = SentenceTransformer(model_id, trust_remote_code=True, device=device)
        # Cap sequence length to avoid 96+ GB attention buffers on long Java methods.
        # Jina v2 defaults to 8192 tokens; 512 is sufficient for most methods.
        self._model.max_seq_length = 512
        # get_embedding_dimension is the modern name; fall back for older versions
        _dim_method = getattr(self._model, "get_embedding_dimension", None) or \
                      getattr(self._model, "get_sentence_embedding_dimension")
        log.info("Model loaded. Embedding dim: %d", _dim_method())

    def _get_dim(self) -> int:
        m = getattr(self._model, "get_embedding_dimension", None) or \
            getattr(self._model, "get_sentence_embedding_dimension")
        return m()

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""
        return self._get_dim()

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode a list of texts (code or natural language) into embeddings.

        Args:
            texts:      List of strings to encode.
            batch_size: Mini-batch size for the model forward pass.

        Returns:
            np.ndarray float32 of shape [len(texts), D], L2-normalised.
            Suitable for both NL prompts (Tool A) and code snippets (Tool B).
        """
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return np.array(embeddings, dtype=np.float32)
