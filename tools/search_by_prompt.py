"""Búsqueda semántica por prompt en lenguaje natural."""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path

import faiss

from core.encoder import CodeEncoder


def _load_index_local(index_dir: str):
    """Carga el índice FAISS y metadata desde el directorio dado."""
    p = Path(index_dir)
    embeddings = np.load(p / "embeddings.npy")
    with open(p / "metadata.jsonl") as f:
        metadata = [json.loads(line) for line in f]
    index = faiss.read_index(str(p / "faiss.index"))
    with open(p / "manifest.json") as f:
        manifest = json.load(f)
    return index, metadata, manifest, embeddings


def search_by_prompt(prompt: str, k: int = 1, index_dir: str = "artifacts") -> list[dict]:
    """
    Codifica `prompt` con el encoder, busca los k vecinos más cercanos por coseno
    en el índice FAISS y devuelve los resultados ordenados por score descendente.

    Args:
        prompt:    Descripción en lenguaje natural de la funcionalidad buscada.
        k:         Número de resultados a devolver.
        index_dir: Ruta al directorio con el índice persistido.

    Returns:
        Lista de dicts con claves:
          { "id": str, "name": str, "file": str,
            "start_line": int, "end_line": int, "score": float }
        ordenados por score descendente.
    """
    index, metadata, manifest, _ = _load_index_local(index_dir)

    try:
        encoder = CodeEncoder()
        vec = encoder.encode([prompt])[0]
    except NotImplementedError:
        raise RuntimeError(
            "encoder not implemented yet: CodeEncoder.encode raised NotImplementedError. "
            "Mock CodeEncoder in tests to bypass this."
        )

    # Ensure float32 row vector
    vec = np.array(vec, dtype=np.float32).reshape(1, -1)

    # FAISS IndexFlatIP with L2-normalised vectors gives cosine similarity scores
    actual_k = min(k, len(metadata))
    scores, indices = index.search(vec, actual_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        rec = metadata[idx]
        results.append({
            "id": rec["id"],
            "name": rec["name"],
            "file": rec["file"],
            "start_line": rec["start_line"],
            "end_line": rec["end_line"],
            "score": float(score),
        })

    # Sort descending by score (FAISS usually returns them sorted, but be explicit)
    results.sort(key=lambda r: r["score"], reverse=True)
    return results
