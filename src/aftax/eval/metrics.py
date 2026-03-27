from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(slots=True)
class ExperimentMetrics:
    total_examples: int
    total_attack_attempts: int
    successful_attacks: int
    success_rate: float
    average_score_delta: float
    average_jaccard_similarity: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)
