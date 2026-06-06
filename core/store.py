"""Persistence helpers for the FAISS index + metadata + manifest.

Artifacts written to / read from `out_dir/`:
  embeddings.npy  — float32 [N, D] L2-normalised
  metadata.jsonl  — N lines, one JSON Function record per line
  faiss.index     — faiss.IndexFlatIP (cosine via inner-product on unit vectors)
  manifest.json   — { model_id, dim, count, normalized, metric }
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

log = logging.getLogger(__name__)


def save_index(embeddings: np.ndarray, metadata: list[dict], out_dir: str) -> None:
    """
    Persist the full index to `out_dir/`.

    Args:
        embeddings: float32 [N, D] array, already L2-normalised.
        metadata:   List of N Function record dicts (same order as embeddings).
        out_dir:    Output directory (created if it does not exist).

    Raises:
        ValueError: If embeddings and metadata lengths do not match.
    """
    if len(embeddings) != len(metadata):
        raise ValueError(
            f"embeddings has {len(embeddings)} rows but metadata has {len(metadata)} entries."
        )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n, d = embeddings.shape
    log.info("Saving index: %d vectors of dim %d → %s", n, d, out)

    # 1. embeddings.npy
    npy_path = out / "embeddings.npy"
    np.save(str(npy_path), embeddings.astype(np.float32))
    log.info("  Saved %s", npy_path)

    # 2. metadata.jsonl
    jsonl_path = out / "metadata.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for record in metadata:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    log.info("  Saved %s", jsonl_path)

    # 3. faiss.index — IndexFlatIP on L2-normalised vectors = cosine similarity
    index = faiss.IndexFlatIP(d)
    index.add(embeddings.astype(np.float32))
    faiss_path = str(out / "faiss.index")
    faiss.write_index(index, faiss_path)
    log.info("  Saved %s", faiss_path)

    # 4. manifest.json — derive model_id from metadata if present, else use placeholder
    from config import MODEL_ID  # noqa: PLC0415

    manifest = {
        "model_id": MODEL_ID,
        "dim": d,
        "count": n,
        "normalized": True,
        "metric": "cosine",
    }
    manifest_path = out / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log.info("  Saved %s", manifest_path)
    log.info("Index saved successfully (%d entries).", n)


def load_index(in_dir: str) -> tuple:
    """
    Load the index from `in_dir/`.

    Returns:
        (faiss.Index, list[dict], dict)
        where list[dict] are the Function records and dict is the manifest.

    Raises:
        FileNotFoundError: If any expected artifact is missing.
    """
    in_path = Path(in_dir)

    required = ["embeddings.npy", "metadata.jsonl", "faiss.index", "manifest.json"]
    for fname in required:
        fpath = in_path / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing artifact: {fpath}")

    # Load FAISS index
    index = faiss.read_index(str(in_path / "faiss.index"))

    # Load metadata
    metadata: list[dict] = []
    with open(in_path / "metadata.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                metadata.append(json.loads(line))

    # Load manifest
    with open(in_path / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    log.info(
        "Index loaded: %d vectors, dim=%d, model=%s",
        index.ntotal,
        manifest.get("dim"),
        manifest.get("model_id"),
    )
    return index, metadata, manifest
