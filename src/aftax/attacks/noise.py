from __future__ import annotations

from aftax.attacks.base import AttackEdit, AttackResult, BaseAttack
from aftax.utils.text import detokenized_join, tokenize


class CharacterNoiseAttack(BaseAttack):
    def __init__(self, max_changes: int = 1) -> None:
        self.max_changes = max_changes

    def generate(self, text: str) -> list[AttackResult]:
        tokens = tokenize(text)
        results: list[AttackResult] = []
        changes = 0
        for idx, token in enumerate(tokens):
            if len(token) < 4:
                continue
            noisy = token[:-1] + token[-1].upper().lower()
            swapped = token[:-2] + token[-1] + token[-2] if len(token) >= 5 else token
            if swapped != token:
                edited = tokens.copy()
                edited[idx] = swapped
                results.append(
                    AttackResult(
                        attack_name="character_noise",
                        original_text=text,
                        attacked_text=detokenized_join(edited),
                        edits=[AttackEdit(token, swapped, idx, "character_swap")],
                        metadata={"change_count": 1},
                    )
                )
                changes += 1
            if changes >= self.max_changes:
                break
        return results
