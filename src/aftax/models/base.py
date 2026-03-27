from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ModelPrediction:
    label: str
    score: float
    probabilities: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseTextModel(ABC):
    @abstractmethod
    def predict(self, text: str) -> ModelPrediction:
        raise NotImplementedError
