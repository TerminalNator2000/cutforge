"""Single-source staging helper for packaging the canonical Voice & Avatar Bank seed.

Ensures the Windows package always ships a byte-identical copy of the single
canonical `bank/bank.example.json` — never a hand-maintained second file.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CANONICAL_SEED = REPO_ROOT / "bank" / "bank.example.json"


def stage_canonical_seed(dist_app_dir: Path, *, canonical_seed: Path | None = None) -> Path:
    """Copy the canonical `bank/bank.example.json` into `<dist_app_dir>/bank/bank.example.json`."""
    src = (canonical_seed or CANONICAL_SEED).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Canonical bank seed not found: {src}")
    dst = dist_app_dir.resolve() / "bank" / "bank.example.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    dest_file: Path | None = None
    target_dir: Path | None = None
    i = 0
    while i < len(args):
        if args[i] == "--dest" and i + 1 < len(args):
            cand = Path(args[i + 1])
            if cand.suffix.lower() == ".json":
                dest_file = cand
            else:
                target_dir = cand
            i += 2
        else:
            target_dir = Path(args[i])
            i += 1

    if dest_file is not None:
        src = CANONICAL_SEED.resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Canonical bank seed not found: {src}")
        dst = dest_file.resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        staged = dst
    else:
        staged = stage_canonical_seed(target_dir or (REPO_ROOT / "dist" / "CutForge"))
    print(f"STAGED_SEED: {staged} ({staged.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
