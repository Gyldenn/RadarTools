"""
Extracts Java method records from all .java files under data/raw/.

For each method found, produces a Function record dict:
  {
    "id": "<file_relative>::<name>::<start_line>-<end_line>",
    "name": str,
    "file": str,           # path relative to data/raw/
    "functionality": str,  # first-level subdirectory inside data/raw/
    "start_line": int,
    "end_line": int,
    "n_tokens": int,       # len(code.split())
    "code": str,
  }

Usage:
    from data.extract import extract_functions
    records = extract_functions()          # uses default data/raw/
    records = extract_functions("/path/to/raw")
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = _HERE / "raw"


def _get_parser():
    """Return a tree-sitter Parser configured for Java."""
    import tree_sitter_java  # noqa: PLC0415
    import tree_sitter       # noqa: PLC0415

    lang = tree_sitter.Language(tree_sitter_java.language())
    return tree_sitter.Parser(lang)


def _find_method_nodes(node) -> Iterator:
    """Recursively yield all method_declaration nodes in the tree."""
    if node.type == "method_declaration":
        yield node
    for child in node.children:
        yield from _find_method_nodes(child)


def _extract_from_file(
    java_path: Path,
    raw_dir: Path,
    parser,
) -> list[dict]:
    """Parse one .java file and return a list of Function records."""
    try:
        source_bytes = java_path.read_bytes()
    except OSError as exc:
        log.warning("Cannot read %s: %s", java_path, exc)
        return []

    try:
        tree = parser.parse(source_bytes)
    except Exception as exc:
        log.warning("Parse error in %s: %s", java_path, exc)
        return []

    # Relative path from raw_dir (used in record "file" and "id")
    try:
        rel_path = java_path.relative_to(raw_dir)
    except ValueError:
        rel_path = java_path

    rel_str = rel_path.as_posix()

    # "functionality" = first component of the relative path
    parts = rel_path.parts
    functionality = parts[0] if len(parts) > 1 else ""

    records: list[dict] = []

    for method_node in _find_method_nodes(tree.root_node):
        # Extract method name from the identifier child
        name = ""
        for child in method_node.children:
            if child.type == "identifier":
                name = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="replace")
                break

        if not name:
            continue

        start_line = method_node.start_point[0] + 1  # tree-sitter is 0-based
        end_line = method_node.end_point[0] + 1
        code = source_bytes[method_node.start_byte:method_node.end_byte].decode(
            "utf-8", errors="replace"
        )
        n_tokens = len(code.split())
        record_id = f"{rel_str}::{name}::{start_line}-{end_line}"

        records.append(
            {
                "id": record_id,
                "name": name,
                "file": rel_str,
                "functionality": functionality,
                "start_line": start_line,
                "end_line": end_line,
                "n_tokens": n_tokens,
                "code": code,
            }
        )

    return records


def extract_functions(raw_dir: str | None = None) -> list[dict]:
    """
    Walk *raw_dir* recursively and extract Java methods.

    Args:
        raw_dir: Path to the root directory containing .java files.
                 Defaults to data/raw/ relative to this module.

    Returns:
        List of Function record dicts.
    """
    raw_path = Path(raw_dir) if raw_dir else DEFAULT_RAW_DIR

    if not raw_path.exists():
        log.warning("raw_dir does not exist: %s", raw_path)
        return []

    parser = _get_parser()

    java_files = list(raw_path.rglob("*.java"))
    log.info("Found %d .java files in %s", len(java_files), raw_path)

    all_records: list[dict] = []
    for java_file in java_files:
        records = _extract_from_file(java_file, raw_path, parser)
        all_records.extend(records)

    log.info("Extracted %d method records total.", len(all_records))
    return all_records


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    records = extract_functions()
    print(f"Total records: {len(records)}")
    if records:
        import json
        print(json.dumps(records[0], indent=2))
