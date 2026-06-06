"""
Downloads the IJaDataset 2.0 – BigCloneBench Reduced Version from the
jeffsvajlenko/BigCloneEval GitHub release and extracts it to data/raw/.

Usage:
    python -m data.download
    # or directly:
    python data/download.py

Idempotent: if data/raw/ already has content, the download is skipped.
If network access is unavailable or the download fails, the script logs
the error, instructs the user where to place the file, and exits with
code 1.
"""
from __future__ import annotations

import logging
import os
import sys
import zipfile
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths — resolved relative to this file so the script is location-agnostic.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
RAW_DIR = _HERE / "raw"

# GitHub release asset URL for IJaDataset 2.0 – BigCloneBench Reduced Version
# Repository: jeffsvajlenko/BigCloneEval
RELEASE_URL = (
    "https://github.com/jeffsvajlenko/BigCloneEval/releases/download/"
    "bigclonebench/IJaDataset-2.0-BigCloneBench.zip"
)
ZIP_NAME = "IJaDataset-2.0-BigCloneBench.zip"


def _raw_has_content() -> bool:
    """Return True if data/raw/ already contains at least one file."""
    if not RAW_DIR.exists():
        return False
    return any(RAW_DIR.iterdir())


def _download(url: str, dest: Path) -> None:
    """Stream-download *url* to *dest*, showing progress."""
    try:
        import urllib.request

        log.info("Downloading %s …", url)
        with urllib.request.urlopen(url, timeout=120) as response:
            total = response.headers.get("Content-Length")
            total = int(total) if total else None
            downloaded = 0
            chunk_size = 1024 * 64  # 64 KB
            with open(dest, "wb") as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"\r  {downloaded / 1e6:.1f} MB / {total / 1e6:.1f} MB  ({pct:.1f}%)", end="", flush=True)
        print()  # newline after progress
        log.info("Download complete: %s", dest)
    except Exception as exc:
        if dest.exists():
            dest.unlink()
        raise exc


def _extract(zip_path: Path, out_dir: Path) -> None:
    """Extract *zip_path* into *out_dir*."""
    log.info("Extracting %s → %s …", zip_path, out_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    log.info("Extraction complete.")


def download() -> None:
    """Main entry-point: download and extract the corpus."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if _raw_has_content():
        log.info("data/raw/ already has content — skipping download.")
        return

    zip_dest = RAW_DIR.parent / ZIP_NAME  # store zip alongside data/

    # Download
    try:
        _download(RELEASE_URL, zip_dest)
    except Exception as exc:
        log.error("Download failed: %s", exc)
        log.error(
            "\n"
            "  Could not download the corpus automatically.\n"
            "  Please download the file manually from:\n"
            "    %s\n"
            "  and place the extracted contents in:\n"
            "    %s\n",
            RELEASE_URL,
            RAW_DIR,
        )
        sys.exit(1)

    # Extract
    try:
        _extract(zip_dest, RAW_DIR)
    except Exception as exc:
        log.error("Extraction failed: %s", exc)
        log.error(
            "\n"
            "  Extraction failed. Please extract the ZIP manually into:\n"
            "    %s\n",
            RAW_DIR,
        )
        sys.exit(1)
    finally:
        if zip_dest.exists():
            zip_dest.unlink()
            log.info("Removed temporary zip file.")


if __name__ == "__main__":
    download()
