from __future__ import annotations

from collections import Counter

import pandas as pd


class ClusterLabeler:
    def label_clusters(self, frame: pd.DataFrame, cluster_column: str = "cluster_id") -> dict[int, str]:
        labels: dict[int, str] = {}
        for cluster_id, group in frame.groupby(cluster_column):
            attack_mode = Counter(group["attack_name"]).most_common(1)[0][0]
            edit_mode = Counter(group["edit_type"]).most_common(1)[0][0]
            negation_shift = (group["attacked_has_negation"] - group["original_has_negation"]).mean()
            polarity_shift = (group["replacement_token_polarity"] - group["changed_token_polarity"]).mean()

            if "negation" in edit_mode or abs(negation_shift) > 0.5:
                title = "Negation-sensitive reversal"
            elif attack_mode == "synonym_substitution" and polarity_shift != 0:
                title = "Lexical polarity substitution"
            elif attack_mode == "character_noise":
                title = "Surface-form brittleness"
            else:
                title = "Semantic-near perturbation instability"

            labels[int(cluster_id)] = title
        return labels
