from aftax.attacks.negation import NegationRewriteAttack
from aftax.attacks.synonym import SynonymSubstitutionAttack


def test_synonym_attack_produces_candidates() -> None:
    attack = SynonymSubstitutionAttack(max_changes=2)
    results = attack.generate("the design is clean and intuitive")
    assert len(results) >= 1
    assert results[0].attack_name == "synonym_substitution"


def test_negation_attack_inserts_or_drops_negation() -> None:
    attack = NegationRewriteAttack(max_changes=1)
    results = attack.generate("the lecture was engaging")
    assert len(results) == 1
    assert "not" in results[0].attacked_text
