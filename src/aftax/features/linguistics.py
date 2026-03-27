from __future__ import annotations

from aftax.utils.text import tokenize


POSITIVE_CUES = {"good", "great", "excellent", "helpful", "fine", "engaging", "intuitive"}
NEGATIVE_CUES = {"bad", "poor", "boring", "dull", "terrible", "frustrating", "slow"}
NEGATORS = {"not", "never", "no"}


def infer_pos(token: str) -> str:
    if token.endswith("ly"):
        return "ADV"
    if token.endswith("ing") or token.endswith("ed"):
        return "VERB"
    if token.endswith("ous") or token.endswith("ive") or token.endswith("ful"):
        return "ADJ"
    if token in NEGATORS:
        return "PART"
    if token in POSITIVE_CUES | NEGATIVE_CUES:
        return "ADJ"
    return "OTHER"


def lexical_polarity(token: str) -> int:
    if token in POSITIVE_CUES:
        return 1
    if token in NEGATIVE_CUES:
        return -1
    return 0


def sentence_has_polarity_conflict(text: str) -> bool:
    tokens = tokenize(text)
    pos = any(t in POSITIVE_CUES for t in tokens)
    neg = any(t in NEGATIVE_CUES for t in tokens)
    return pos and neg
