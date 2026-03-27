from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

TOKEN_RE = re.compile(r"\b\w+\b")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "to", "of",
    "for", "with", "such", "this", "that", "it", "be", "on", "in", "at", "as", "by",
    "i", "you", "he", "she", "they", "we", "not", "no", "never"
}


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def detokenized_join(tokens: Iterable[str]) -> str:
    return normalize_whitespace(" ".join(tokens))


def contains_negation(text: str) -> bool:
    tokens = tokenize(text)
    negators = {"not", "never", "no", "none", "hardly", "scarcely", "barely"}
    return any(t in negators or t.endswith("n't") for t in tokens)


def jaccard_similarity(text_a: str, text_b: str) -> float:
    a = set(tokenize(text_a))
    b = set(tokenize(text_b))
    if not a and not b:
        return 1.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


def token_frequency(tokens: list[str]) -> Counter[str]:
    return Counter(tokens)
