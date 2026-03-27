from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class TextExample:
    example_id: str
    text: str
    label: str
    metadata: dict[str, Any] = field(default_factory=dict)
