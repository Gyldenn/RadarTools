"""
Build the dedup index from scratch.

Orchestrates:
  1. Extract Java methods from data/raw/
  2. Filter methods with n_tokens < MIN_TOKENS
  3. Encode with CodeEncoder (Jina)
  4. Persist index with save_index()

Usage:
    python -m pipeline.build_index
    # or with a custom raw_dir / out_dir:
    python -m pipeline.build_index --raw-dir /path/to/raw --out-dir /path/to/artifacts
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# Ensure project root is on sys.path when run as a module from any CWD.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import INDEX_DIR, MIN_TOKENS  # noqa: E402
from core.encoder import CodeEncoder      # noqa: E402
from core.store import save_index         # noqa: E402
from data.extract import extract_functions  # noqa: E402


def _sample_stratified(records: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Return up to `n` records sampled proportionally across functionality buckets."""
    import random
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = {}
    for r in records:
        buckets.setdefault(r["functionality"], []).append(r)
    result: list[dict] = []
    # Proportional allocation: each bucket gets round(n * bucket_size / total)
    total = len(records)
    for func, items in buckets.items():
        quota = max(1, round(n * len(items) / total))
        result.extend(rng.sample(items, min(quota, len(items))))
    # Trim or top-up to exactly n (rounding may over/under-shoot by a few)
    rng.shuffle(result)
    return result[:n]


def build_index(
    raw_dir: str | None = None,
    out_dir: str | None = None,
    max_functions: int | None = None,
) -> None:
    """
    Full pipeline: extract → filter → (optional subsample) → encode → persist.

    Args:
        raw_dir:       Directory with .java source files. Defaults to data/raw/.
        out_dir:       Output directory for artifacts. Defaults to config.INDEX_DIR.
        max_functions: If set, subsample this many functions (stratified by
                       functionality) before encoding. Useful for quick tests.
    """
    if out_dir is None:
        # Resolve INDEX_DIR relative to project root
        out_dir = str(_PROJECT_ROOT / INDEX_DIR)

    t_start = time.perf_counter()

    # -------------------------------------------------------------------------
    # Step 1: Extract
    # -------------------------------------------------------------------------
    log.info("=== Step 1: Extracting Java methods ===")
    records = extract_functions(raw_dir)
    n_extracted = len(records)
    log.info("Extracted %d method records.", n_extracted)

    if n_extracted == 0:
        log.warning(
            "No Java methods found in data/raw/. "
            "Run `python -m data.download` first, or place .java files in data/raw/. "
            "Aborting index build."
        )
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Step 2: Filter
    # -------------------------------------------------------------------------
    log.info("=== Step 2: Filtering (MIN_TOKENS=%d) ===", MIN_TOKENS)
    filtered = [r for r in records if r["n_tokens"] >= MIN_TOKENS]
    n_filtered = len(filtered)
    log.info(
        "After filter: %d / %d records kept (removed %d short methods).",
        n_filtered,
        n_extracted,
        n_extracted - n_filtered,
    )

    # -------------------------------------------------------------------------
    # Step 2b: Subsample (optional)
    # -------------------------------------------------------------------------
    if max_functions is not None and n_filtered > max_functions:
        filtered = _sample_stratified(filtered, max_functions)
        log.info(
            "Subsampled to %d functions (stratified across %d functionality buckets).",
            len(filtered),
            len({r["functionality"] for r in filtered}),
        )
        n_filtered = len(filtered)

    if n_filtered == 0:
        log.error(
            "All records were filtered out (MIN_TOKENS=%d). "
            "Verify that the corpus contains methods with at least %d tokens.",
            MIN_TOKENS,
            MIN_TOKENS,
        )
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Step 3: Encode
    # -------------------------------------------------------------------------
    log.info("=== Step 3: Encoding with CodeEncoder ===")
    encoder = CodeEncoder()
    texts = [r["code"] for r in filtered]
    embeddings = encoder.encode(texts, batch_size=128)
    log.info(
        "Encoded %d texts → embeddings shape %s, dtype=%s.",
        len(texts),
        embeddings.shape,
        embeddings.dtype,
    )

    # -------------------------------------------------------------------------
    # Step 4: Persist
    # -------------------------------------------------------------------------
    log.info("=== Step 4: Saving index to %s ===", out_dir)
    save_index(embeddings, filtered, out_dir)

    elapsed = time.perf_counter() - t_start
    log.info(
        "=== Build complete in %.1f s — %d functions indexed ===",
        elapsed,
        n_filtered,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build the dedup code-index from a Java corpus."
    )
    p.add_argument(
        "--raw-dir",
        default=None,
        metavar="DIR",
        help="Path to the directory containing .java files (default: data/raw/).",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        metavar="DIR",
        help=f"Output directory for artifacts (default: {INDEX_DIR}/).",
    )
    p.add_argument(
        "--max-functions",
        type=int,
        default=None,
        metavar="N",
        help="Subsample N functions (stratified by functionality) before encoding.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_index(raw_dir=args.raw_dir, out_dir=args.out_dir, max_functions=args.max_functions)
