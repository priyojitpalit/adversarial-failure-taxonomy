from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class AttackEdit:
    source_token: str
    target_token: str
    position: int
    edit_type: str


@dataclass(slots=True)
class AttackResult:
    attack_name: str
    original_text: str
    attacked_text: str
    edits: list[AttackEdit]
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAttack(ABC):
    @abstractmethod
    def generate(self, text: str) -> list[AttackResult]:
        raise NotImplementedError
