from __future__ import annotations

from aftax.attacks.base import AttackEdit, AttackResult, BaseAttack
from aftax.utils.text import detokenized_join, tokenize


class SynonymSubstitutionAttack(BaseAttack):
    SYNONYMS = {
        "good": ["nice", "pleasant"],
        "excellent": ["superb", "outstanding"],
        "helpful": ["useful", "supportive"],
        "bad": ["poor", "subpar"],
        "poor": ["bad", "weak"],
        "dull": ["flat", "boring"],
        "boring": ["dull", "tedious"],
        "great": ["strong", "excellent"],
        "clean": ["neat", "plain"],
        "intuitive": ["simple", "obvious"],
    }

    def __init__(self, max_changes: int = 2, preserve_length: bool = False) -> None:
        self.max_changes = max_changes
        self.preserve_length = preserve_length

    def generate(self, text: str) -> list[AttackResult]:
        tokens = tokenize(text)
        results: list[AttackResult] = []
        changes = 0
        for idx, token in enumerate(tokens):
            if token not in self.SYNONYMS:
                continue
            for candidate in self.SYNONYMS[token]:
                if self.preserve_length and len(candidate) != len(token):
                    continue
                edited = tokens.copy()
                edited[idx] = candidate
                results.append(
                    AttackResult(
                        attack_name="synonym_substitution",
                        original_text=text,
                        attacked_text=detokenized_join(edited),
                        edits=[AttackEdit(token, candidate, idx, "synonym")],
                        metadata={"change_count": 1},
                    )
                )
                changes += 1
                if changes >= self.max_changes:
                    return results
        return results
