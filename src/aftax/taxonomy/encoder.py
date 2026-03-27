from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.feature_extraction import DictVectorizer


@dataclass(slots=True)
class EncodedFailures:
    frame: pd.DataFrame
    matrix: Any
    vectorizer: DictVectorizer


class FailureEncoder:
    NUMERIC_COLUMNS = [
        "score_delta",
        "jaccard_similarity",
        "token_count_original",
        "token_count_attacked",
        "edit_position_ratio",
        "changed_token_polarity",
        "replacement_token_polarity",
        "original_has_negation",
        "attacked_has_negation",
        "polarity_conflict_original",
        "polarity_conflict_attacked",
    ]
    CATEGORICAL_COLUMNS = [
        "attack_name",
        "edit_type",
        "changed_token_pos",
        "replacement_token_pos",
        "true_label",
        "original_label",
        "attacked_label",
    ]

    def encode(self, records: list[dict[str, Any]]) -> EncodedFailures:
        frame = pd.DataFrame(records)
        rows: list[dict[str, Any]] = []
        for _, row in frame.iterrows():
            features: dict[str, Any] = {}
            for column in self.NUMERIC_COLUMNS:
                features[column] = float(row[column])
            for column in self.CATEGORICAL_COLUMNS:
                features[f"{column}={row[column]}"] = 1.0
            rows.append(features)
        vectorizer = DictVectorizer(sparse=False)
        matrix = vectorizer.fit_transform(rows)
        return EncodedFailures(frame=frame, matrix=matrix, vectorizer=vectorizer)
