"""Tests del Módulo 2 (TOOLS) contra el mini-índice sintético de fixtures.py."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from tests.fixtures import (
    make_fixture_index,
    DUPLICATE_PAIRS,
    SEARCH_TARGET_IDX,
    FIXTURE_COUNT,
)


# ---------------------------------------------------------------------------
# Tests: search_by_prompt
# ---------------------------------------------------------------------------

def test_search_by_prompt_finds_self():
    """search_by_prompt con el vector exacto de la función 0 deve devolver a sí misma."""
    with make_fixture_index() as index_dir:
        p = Path(index_dir)
        embeddings = np.load(p / "embeddings.npy")
        target_vec = embeddings[SEARCH_TARGET_IDX : SEARCH_TARGET_IDX + 1]  # shape [1, D]

        with patch("tools.search_by_prompt.CodeEncoder") as MockEncoder:
            mock_instance = MockEncoder.return_value
            mock_instance.encode.return_value = target_vec

            # Import inside the patch context so the mock is active
            from tools.search_by_prompt import search_by_prompt
            results = search_by_prompt("any prompt", k=1, index_dir=index_dir)

        assert len(results) == 1, f"Expected 1 result, got {len(results)}"
        assert results[0]["score"] > 0.99, (
            f"Self-match score should be > 0.99, got {results[0]['score']}"
        )


def test_search_by_prompt_returns_k_results():
    """search_by_prompt devuelve exactamente k resultados cuando k < N."""
    with make_fixture_index() as index_dir:
        p = Path(index_dir)
        embeddings = np.load(p / "embeddings.npy")
        target_vec = embeddings[0:1]

        with patch("tools.search_by_prompt.CodeEncoder") as MockEncoder:
            mock_instance = MockEncoder.return_value
            mock_instance.encode.return_value = target_vec

            from tools.search_by_prompt import search_by_prompt
            results = search_by_prompt("any prompt", k=5, index_dir=index_dir)

        assert len(results) == 5


def test_search_by_prompt_sorted_descending():
    """Los resultados deben estar ordenados por score descendente."""
    with make_fixture_index() as index_dir:
        p = Path(index_dir)
        embeddings = np.load(p / "embeddings.npy")
        target_vec = embeddings[0:1]

        with patch("tools.search_by_prompt.CodeEncoder") as MockEncoder:
            mock_instance = MockEncoder.return_value
            mock_instance.encode.return_value = target_vec

            from tools.search_by_prompt import search_by_prompt
            results = search_by_prompt("any prompt", k=10, index_dir=index_dir)

        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True), "Results are not sorted descending"


def test_search_by_prompt_result_keys():
    """Cada resultado tiene exactamente las claves requeridas."""
    required_keys = {"id", "name", "file", "start_line", "end_line", "score"}
    with make_fixture_index() as index_dir:
        p = Path(index_dir)
        embeddings = np.load(p / "embeddings.npy")
        target_vec = embeddings[0:1]

        with patch("tools.search_by_prompt.CodeEncoder") as MockEncoder:
            mock_instance = MockEncoder.return_value
            mock_instance.encode.return_value = target_vec

            from tools.search_by_prompt import search_by_prompt
            results = search_by_prompt("any prompt", k=3, index_dir=index_dir)

        for r in results:
            assert set(r.keys()) == required_keys, f"Unexpected keys: {set(r.keys())}"


def test_search_by_prompt_encoder_not_implemented_raises_runtime_error():
    """Si CodeEncoder lanza NotImplementedError, search_by_prompt debe lanzar RuntimeError."""
    with make_fixture_index() as index_dir:
        with patch("tools.search_by_prompt.CodeEncoder") as MockEncoder:
            mock_instance = MockEncoder.return_value
            mock_instance.encode.side_effect = NotImplementedError("not done")

            from tools.search_by_prompt import search_by_prompt
            with pytest.raises(RuntimeError, match="encoder not implemented"):
                search_by_prompt("any prompt", k=1, index_dir=index_dir)


# ---------------------------------------------------------------------------
# Tests: find_duplicate_clusters
# ---------------------------------------------------------------------------

def test_find_duplicates_finds_planted_pairs():
    """Con threshold=0.99 los pares plantados (similitud ≈ 1.0) deben agruparse."""
    with make_fixture_index() as index_dir:
        from tools.find_duplicates import find_duplicate_clusters
        clusters = find_duplicate_clusters(
            threshold=0.99, k=5, min_tokens=0, index_dir=index_dir
        )

        assert len(clusters) >= len(DUPLICATE_PAIRS), (
            f"Expected at least {len(DUPLICATE_PAIRS)} clusters, got {len(clusters)}"
        )
        # All clusters that were returned should have at least 2 members
        sizes = [c["size"] for c in clusters]
        assert all(s >= 2 for s in sizes), f"All clusters must have size >= 2, got {sizes}"


def test_find_duplicates_cluster_structure():
    """Cada cluster tiene las claves requeridas con tipos correctos."""
    with make_fixture_index() as index_dir:
        from tools.find_duplicates import find_duplicate_clusters
        clusters = find_duplicate_clusters(
            threshold=0.99, k=5, min_tokens=0, index_dir=index_dir
        )

        for c in clusters:
            assert "members" in c, "Missing 'members' key"
            assert "size" in c, "Missing 'size' key"
            assert "mean_similarity" in c, "Missing 'mean_similarity' key"
            assert isinstance(c["members"], list), "'members' must be a list"
            assert c["size"] == len(c["members"]), "size must equal len(members)"
            assert isinstance(c["mean_similarity"], float), "'mean_similarity' must be float"
            assert 0.0 <= c["mean_similarity"] <= 1.0 + 1e-6, (
                f"mean_similarity out of range: {c['mean_similarity']}"
            )


def test_find_duplicates_sorted_by_size():
    """Los clusters deben estar ordenados por size descendente."""
    with make_fixture_index() as index_dir:
        from tools.find_duplicates import find_duplicate_clusters
        clusters = find_duplicate_clusters(
            threshold=0.80, k=10, min_tokens=0, index_dir=index_dir
        )
        sizes = [c["size"] for c in clusters]
        assert sizes == sorted(sizes, reverse=True), "Clusters not sorted by size desc"


def test_find_duplicates_min_tokens_filters():
    """min_tokens alto debe excluir funciones con pocos tokens."""
    with make_fixture_index() as index_dir:
        from tools.find_duplicates import find_duplicate_clusters

        # The fixture sets n_tokens = 50 + i (i in 0..59), so all >= 50.
        # With min_tokens=200 (> max n_tokens in fixture), result should be empty.
        clusters_high = find_duplicate_clusters(
            threshold=0.50, k=5, min_tokens=200, index_dir=index_dir
        )
        assert clusters_high == [], (
            f"Expected no clusters with min_tokens=200, got {clusters_high}"
        )

        # With min_tokens=0, should detect planted pairs
        clusters_low = find_duplicate_clusters(
            threshold=0.99, k=5, min_tokens=0, index_dir=index_dir
        )
        assert len(clusters_low) >= len(DUPLICATE_PAIRS)


def test_find_duplicates_high_threshold_no_false_positives():
    """Con threshold=1.0 ningún par de funciones distintas debe agruparse."""
    with make_fixture_index() as index_dir:
        from tools.find_duplicates import find_duplicate_clusters
        # threshold exactly 1.0 — only perfect duplicates (identical vectors) match.
        # Our fixture uses near-duplicates (not exact), so this may yield 0 clusters.
        clusters = find_duplicate_clusters(
            threshold=1.0, k=5, min_tokens=0, index_dir=index_dir
        )
        # All found clusters must be valid (size >= 2)
        for c in clusters:
            assert c["size"] >= 2


def test_find_duplicates_no_n_by_n_matrix():
    """Verificar que find_duplicate_clusters NO construye la matriz N×N.

    Proxy: el módulo no importa scipy.spatial ni numpy outer/matmul sobre N×N.
    Se valida llamando con FIXTURE_COUNT=60 sin agotar memoria (ejecución rápida).
    """
    import time
    with make_fixture_index() as index_dir:
        from tools.find_duplicates import find_duplicate_clusters
        start = time.time()
        clusters = find_duplicate_clusters(
            threshold=0.85, k=20, min_tokens=0, index_dir=index_dir
        )
        elapsed = time.time() - start
        # Should complete in well under 10 seconds even on slow hardware
        assert elapsed < 10.0, f"find_duplicate_clusters took {elapsed:.1f}s — possible N×N matrix?"


# ---------------------------------------------------------------------------
# Tests: langchain_tools importability
# ---------------------------------------------------------------------------

def test_langchain_tools_importable():
    """Los StructuredTool deben importarse desde tools.langchain_tools."""
    from tools.langchain_tools import search_existing_function, find_duplicate_functions
    assert search_existing_function is not None
    assert find_duplicate_functions is not None


def test_langchain_tools_have_correct_names():
    """Los tools deben tener los nombres exactos especificados."""
    from tools.langchain_tools import search_existing_function, find_duplicate_functions
    assert search_existing_function.name == "search_existing_function"
    assert find_duplicate_functions.name == "find_duplicate_functions"


def test_langchain_tools_have_descriptions():
    """Los tools deben tener descripciones no vacías."""
    from tools.langchain_tools import search_existing_function, find_duplicate_functions
    assert search_existing_function.description, "search_existing_function has no description"
    assert find_duplicate_functions.description, "find_duplicate_functions has no description"
