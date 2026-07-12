"""Allows `pytest` to be run from the repo root.

Each algorithm folder is self-contained (implementation + test living side
by side, importable directly when you `cd` into that folder — see each
README's "Tests" section). This conftest additionally puts every such
folder on sys.path so the full suite also runs from the project root with
a single `pytest` invocation, e.g. in CI.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
for test_file in ROOT.rglob("test_*.py"):
    folder = str(test_file.parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
