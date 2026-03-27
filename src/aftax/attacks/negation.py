from __future__ import annotations

from aftax.attacks.base import AttackEdit, AttackResult, BaseAttack
from aftax.utils.text import detokenized_join, tokenize


class NegationRewriteAttack(BaseAttack):
    def __init__(self, max_changes: int = 1) -> None:
        self.max_changes = max_changes

    def generate(self, text: str) -> list[AttackResult]:
        tokens = tokenize(text)
        results: list[AttackResult] = []

        if "not" in tokens:
            idx = tokens.index("not")
            edited = [t for i, t in enumerate(tokens) if i != idx]
            results.append(
                AttackResult(
                    attack_name="negation_rewrite",
                    original_text=text,
                    attacked_text=detokenized_join(edited),
                    edits=[AttackEdit("not", "", idx, "negation_drop")],
                    metadata={"change_count": 1},
                )
            )
            return results

        for idx, token in enumerate(tokens):
            if token in {"good", "bad", "boring", "helpful", "engaging", "poor"}:
                edited = tokens.copy()
                edited.insert(idx, "not")
                results.append(
                    AttackResult(
                        attack_name="negation_rewrite",
                        original_text=text,
                        attacked_text=detokenized_join(edited),
                        edits=[AttackEdit("", "not", idx, "negation_insert")],
                        metadata={"change_count": 1},
                    )
                )
                break
        return results[: self.max_changes]
