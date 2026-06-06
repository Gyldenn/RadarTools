"""Detección de funciones duplicadas o redundantes mediante búsqueda FAISS + grafos."""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from typing import Any

import faiss
import networkx as nx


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


def find_duplicate_clusters(
    threshold: float = 0.85,
    k: int = 20,
    min_tokens: int = 40,
    index_dir: str = "artifacts",
) -> list[dict]:
    """
    Detecta clusters de funciones semánticamente similares (duplicados) sin
    materializar la matriz N×N completa.

    Algoritmo:
      1. Para cada función, busca sus `k` vecinos más cercanos en FAISS.
      2. Retiene pares con score >= threshold (excluye auto-pares).
      3. Construye un grafo de similitud con networkx.
      4. Devuelve las componentes conexas como clusters.

    Args:
        threshold:  Umbral mínimo de similitud coseno para considerar un par duplicado.
        k:          Vecinos a consultar por función en FAISS.
        min_tokens: Filtra funciones con n_tokens < min_tokens antes de analizar.
        index_dir:  Ruta al directorio con el índice persistido.

    Returns:
        Lista de dicts ordenados por size descendente:
          { "members": [id, ...], "size": int, "mean_similarity": float }
    """
    index, metadata, manifest, embeddings = _load_index_local(index_dir)

    # --- 1. Filtrar por min_tokens -------------------------------------------
    # valid_positions maps position-in-embeddings to metadata record
    valid: list[tuple[int, dict]] = [
        (i, rec)
        for i, rec in enumerate(metadata)
        if rec.get("n_tokens", 0) >= min_tokens
    ]

    if not valid:
        return []

    valid_indices = [pos for pos, _ in valid]

    # Sub-embeddings for valid entries only
    sub_embeddings = embeddings[valid_indices]  # shape [M, D]

    # Build a position->id mapping for graph nodes
    pos_to_id: dict[int, str] = {pos: rec["id"] for pos, rec in valid}

    # --- 2. Para cada vector, buscar k+1 vecinos en FAISS -------------------
    # k+1 because index.search may return self as a neighbour
    search_k = min(k + 1, index.ntotal)

    # Batch search: query all valid vectors at once (no N×N matrix)
    all_scores, all_idxs = index.search(sub_embeddings.astype(np.float32), search_k)

    # --- 3. Construir grafo de similitud ------------------------------------
    G = nx.Graph()
    # Add all valid function IDs as nodes
    for _, rec in valid:
        G.add_node(rec["id"])

    for query_local_i, (scores_row, idxs_row) in enumerate(zip(all_scores, all_idxs)):
        query_global_pos = valid_indices[query_local_i]
        query_id = pos_to_id[query_global_pos]

        for score, neighbour_global_pos in zip(scores_row, idxs_row):
            if neighbour_global_pos < 0:
                continue
            # Exclude self-pair
            if neighbour_global_pos == query_global_pos:
                continue
            # Only keep edges where the neighbour is also a valid (filtered) node
            if neighbour_global_pos not in pos_to_id:
                continue
            if score < threshold:
                continue
            neighbour_id = pos_to_id[neighbour_global_pos]
            # Avoid duplicate edges (graph is undirected)
            if not G.has_edge(query_id, neighbour_id):
                G.add_edge(query_id, neighbour_id, weight=float(score))

    # --- 4. Componentes conexas con >= 2 nodos = clusters duplicados --------
    clusters: list[dict] = []
    for component in nx.connected_components(G):
        if len(component) < 2:
            continue
        members = sorted(component)
        subgraph = G.subgraph(members)
        edge_weights = [d["weight"] for _, _, d in subgraph.edges(data=True)]
        mean_sim = float(np.mean(edge_weights)) if edge_weights else 0.0
        clusters.append({
            "members": members,
            "size": len(members),
            "mean_similarity": mean_sim,
        })

    # Sort by size descending, then by mean_similarity descending for ties
    clusters.sort(key=lambda c: (c["size"], c["mean_similarity"]), reverse=True)
    return clusters
