from __future__ import annotations

from typing import Any

from aftax.attacks.base import BaseAttack
from aftax.attacks.negation import NegationRewriteAttack
from aftax.attacks.noise import CharacterNoiseAttack
from aftax.attacks.synonym import SynonymSubstitutionAttack


ATTACK_REGISTRY = {
    "synonym_substitution": SynonymSubstitutionAttack,
    "negation_rewrite": NegationRewriteAttack,
    "character_noise": CharacterNoiseAttack,
}


def build_attack(name: str, params: dict[str, Any]) -> BaseAttack:
    if name not in ATTACK_REGISTRY:
        raise KeyError(f"Unknown attack: {name}")
    return ATTACK_REGISTRY[name](**params)
