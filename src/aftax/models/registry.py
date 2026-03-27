from __future__ import annotations

from typing import Any

from aftax.models.base import BaseTextModel
from aftax.models.keyword_baseline import KeywordSentimentModel


MODEL_REGISTRY = {
    "keyword_sentiment": KeywordSentimentModel,
}


def build_model(name: str, params: dict[str, Any]) -> BaseTextModel:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model: {name}")
    return MODEL_REGISTRY[name](**params)
