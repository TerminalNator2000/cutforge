"""Module entry point for `python3 -m cutforge ...`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
