from __future__ import annotations

from pathlib import Path
from typing import Iterable


def write_markdown(path: str | Path, title: str, lines: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {title}\n\n")
        for line in lines:
            handle.write(line.rstrip() + "\n")
