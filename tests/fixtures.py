"""
Mini-índice sintético para tests. Genera 60 funciones con vectores deterministas
en un directorio temporal, respetando exactamente el formato de artifacts/.

Uso:
    from tests.fixtures import make_fixture_index
    with make_fixture_index() as index_dir:
        # index_dir apunta a un dir temporal con los 4 artefactos
        result = search_by_prompt("sort a list", index_dir=index_dir)
"""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import faiss
import numpy as np

from config import MODEL_ID

# ---------------------------------------------------------------------------
# Dimensión sintética. Usando 128 en lugar de la dim real del modelo (768)
# para que los tests corran sin GPU y en milisegundos.
# ---------------------------------------------------------------------------
FIXTURE_DIM = 128
FIXTURE_COUNT = 60

# Funciones "duplicadas" plantadas: pares 0-1, 2-3, 4-5 son casi idénticos.
# Cada grupo comparte el mismo vector base + pequeño ruido.
DUPLICATE_PAIRS = [(0, 1), (2, 3), (4, 5)]

# Función índice 0 es la "target" para búsqueda por prompt.
SEARCH_TARGET_IDX = 0


def _make_function_record(i: int) -> dict:
    return {
        "id": f"Foo.java::method_{i}::10-20",
        "name": f"method_{i}",
        "file": f"src/Foo_{i}.java",
        "functionality": f"func_{i // 10}",
        "start_line": 10,
        "end_line": 20,
        "n_tokens": 50 + i,
        "code": f"public void method_{i}() {{ return {i}; }}",
    }


def _make_embeddings() -> np.ndarray:
    """
    Genera vectores deterministas float32 [FIXTURE_COUNT, FIXTURE_DIM] L2-normalizados.

    - Pares duplicados comparten el mismo vector base; el segundo miembro tiene ruido 1e-4.
    - El resto de los vectores son ortogonales entre sí (simulan funciones distintas).
    """
    rng = np.random.default_rng(seed=42)
    vecs = rng.standard_normal((FIXTURE_COUNT, FIXTURE_DIM)).astype(np.float32)

    # Plantar duplicados
    for a, b in DUPLICATE_PAIRS:
        vecs[b] = vecs[a] + rng.standard_normal(FIXTURE_DIM).astype(np.float32) * 1e-4

    # L2-normalizar
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / norms
    return vecs


def _build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def write_fixture_to(out_dir: str) -> None:
    """Materializa el mini-índice en `out_dir` (debe existir)."""
    out = Path(out_dir)

    embeddings = _make_embeddings()
    metadata = [_make_function_record(i) for i in range(FIXTURE_COUNT)]
    index = _build_faiss_index(embeddings)

    np.save(str(out / "embeddings.npy"), embeddings)

    with open(out / "metadata.jsonl", "w") as f:
        for rec in metadata:
            f.write(json.dumps(rec) + "\n")

    faiss.write_index(index, str(out / "faiss.index"))

    manifest = {
        "model_id": MODEL_ID,
        "dim": FIXTURE_DIM,
        "count": FIXTURE_COUNT,
        "normalized": True,
        "metric": "cosine",
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


@contextmanager
def make_fixture_index():
    """Context manager que crea el mini-índice en un dir temporal y lo limpia al salir."""
    with tempfile.TemporaryDirectory(prefix="dedup_fixture_") as tmpdir:
        write_fixture_to(tmpdir)
        yield tmpdir
