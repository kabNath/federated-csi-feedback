"""Make the repository root importable so `from src...` works from a clean clone.

The package lives at the repository root under `src/` and is not installed, so
`pytest -q` in a fresh clone failed at collection with `ModuleNotFoundError: No
module named 'src'`. Every test count quoted in this repository was, until
2026-12-15, reproducible only with `PYTHONPATH` set by hand -- which is to say,
reproducible on the machine that wrote it and nowhere else. A number that
depends on an unstated environment variable is not a reproducible number.

There is no `pyproject.toml` here to carry `[tool.pytest.ini_options]
pythonpath`, so this file does the same job in the way pytest supports without
one: a root `conftest.py` is imported before collection and its directory is
prepended to `sys.path`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
