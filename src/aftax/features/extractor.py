from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from aftax.attacks.base import AttackEdit
from aftax.features.linguistics import infer_pos, lexical_polarity, sentence_has_polarity_conflict
from aftax.utils.text import contains_negation, jaccard_similarity, tokenize


@dataclass(slots=True)
class FailureFeatureRecord:
    example_id: str
    attack_name: str
    true_label: str
    original_label: str
    attacked_label: str
    original_score: float
    attacked_score: float
    score_delta: float
    jaccard_similarity: float
    token_count_original: int
    token_count_attacked: int
    changed_token: str
    replacement_token: str
    edit_type: str
    edit_position: int
    edit_position_ratio: float
    changed_token_pos: str
    replacement_token_pos: str
    changed_token_polarity: int
    replacement_token_polarity: int
    original_has_negation: int
    attacked_has_negation: int
    polarity_conflict_original: int
    polarity_conflict_attacked: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FailureFeatureExtractor:
    def extract(
        self,
        *,
        example_id: str,
        true_label: str,
        attack_name: str,
        original_text: str,
        attacked_text: str,
        edit: AttackEdit,
        original_label: str,
        attacked_label: str,
        original_score: float,
        attacked_score: float,
    ) -> FailureFeatureRecord:
        original_tokens = tokenize(original_text)
        attacked_tokens = tokenize(attacked_text)
        denom = max(len(original_tokens), 1)
        return FailureFeatureRecord(
            example_id=example_id,
            attack_name=attack_name,
            true_label=true_label,
            original_label=original_label,
            attacked_label=attacked_label,
            original_score=original_score,
            attacked_score=attacked_score,
            score_delta=attacked_score - original_score,
            jaccard_similarity=jaccard_similarity(original_text, attacked_text),
            token_count_original=len(original_tokens),
            token_count_attacked=len(attacked_tokens),
            changed_token=edit.source_token,
            replacement_token=edit.target_token,
            edit_type=edit.edit_type,
            edit_position=edit.position,
            edit_position_ratio=edit.position / denom,
            changed_token_pos=infer_pos(edit.source_token) if edit.source_token else "NONE",
            replacement_token_pos=infer_pos(edit.target_token) if edit.target_token else "NONE",
            changed_token_polarity=lexical_polarity(edit.source_token),
            replacement_token_polarity=lexical_polarity(edit.target_token),
            original_has_negation=int(contains_negation(original_text)),
            attacked_has_negation=int(contains_negation(attacked_text)),
            polarity_conflict_original=int(sentence_has_polarity_conflict(original_text)),
            polarity_conflict_attacked=int(sentence_has_polarity_conflict(attacked_text)),
        )
