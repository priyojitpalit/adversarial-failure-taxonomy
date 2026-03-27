from __future__ import annotations

from aftax.models.base import BaseTextModel, ModelPrediction
from aftax.utils.text import tokenize


class KeywordSentimentModel(BaseTextModel):
    POSITIVE = {
        "good", "great", "excellent", "helpful", "intuitive", "clean", "engaging",
        "love", "loved", "surprisingly", "surprise", "promising", "fine"
    }
    NEGATIVE = {
        "bad", "poor", "dull", "slow", "terrible", "disappointing", "crashes",
        "frustrating", "boring", "never", "no", "awful", "painfully"
    }

    def __init__(self, positive_threshold: int = 1, negative_threshold: int = -1) -> None:
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold

    def predict(self, text: str) -> ModelPrediction:
        tokens = tokenize(text)
        score = 0
        negation_window = 0

        for token in tokens:
            if token in {"not", "never", "no"} or token.endswith("n't"):
                negation_window = 2
                score -= 1
                continue

            weight = 0
            if token in self.POSITIVE:
                weight = 1
            elif token in self.NEGATIVE:
                weight = -1

            if negation_window > 0:
                weight *= -1
                negation_window -= 1

            score += weight

        if score >= self.positive_threshold:
            label = "positive"
        elif score <= self.negative_threshold:
            label = "negative"
        else:
            label = "negative"

        total = max(abs(score), 1)
        pos_prob = max(score, 0) / total if score >= 0 else 1 / (total + 1)
        neg_prob = max(-score, 0) / total if score < 0 else 1 / (total + 1)

        return ModelPrediction(
            label=label,
            score=float(score),
            probabilities={"positive": float(pos_prob), "negative": float(neg_prob)},
            metadata={"token_count": len(tokens)},
        )
