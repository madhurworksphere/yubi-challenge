#!/usr/bin/env python3
"""Zero-setup entry point: ``python run.py [options]``.

Identical to ``python -m bondlab`` but works straight from a fresh checkout
without installing the package or exporting ``PYTHONPATH``. The Makefile and
the container both go through the installed package instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from bondlab.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
