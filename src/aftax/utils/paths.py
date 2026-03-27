from __future__ import annotations

from pathlib import Path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_run_dir(base_dir: Path) -> Path:
    runs = sorted([p for p in base_dir.iterdir() if p.is_dir()])
    if not runs:
        raise FileNotFoundError(f"No run directories found under {base_dir}")
    return runs[-1]
