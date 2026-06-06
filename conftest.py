"""Pytest configuration: set env vars before any imports to avoid OpenMP conflicts."""
import os

# Prevent crash when both torch and faiss link their own libomp.
# This is a known issue on macOS with Homebrew-installed faiss + torch.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# NOTE: run test suites in separate processes on macOS to avoid FAISS segfaults
# when LangGraph thread pools and FAISS coexist in the same process:
#   pytest tests/test_tools.py
#   pytest tests/test_agent.py
# Running `pytest tests/` together causes segfaults on macOS Apple Silicon.
#
# For the CLI on macOS Apple Silicon also set:
#   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 (avoids OMP pthread_mutex_init error)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
