from __future__ import annotations

from pathlib import Path

import pandas as pd

from aftax.reports.render import write_markdown
from aftax.storage.io import write_csv, write_json


class TaxonomyReporter:
    def write(
        self,
        output_dir: str | Path,
        assignments: pd.DataFrame,
        cluster_names: dict[int, str],
    ) -> None:
        output_dir = Path(output_dir)
        write_csv(output_dir / "taxonomy_assignments.csv", assignments.to_dict(orient="records"))
        write_json(output_dir / "cluster_names.json", {str(k): v for k, v in cluster_names.items()})

        lines: list[str] = []
        for cluster_id, group in assignments.groupby("cluster_id"):
            lines.append(f"## Cluster {cluster_id}: {cluster_names[int(cluster_id)]}")
            lines.append("")
            lines.append(f"Count: {len(group)}")
            lines.append(f"Primary attack: {group['attack_name'].mode().iloc[0]}")
            lines.append(f"Primary edit type: {group['edit_type'].mode().iloc[0]}")
            lines.append(f"Average score delta: {group['score_delta'].mean():.3f}")
            lines.append(f"Average Jaccard similarity: {group['jaccard_similarity'].mean():.3f}")
            example = group.iloc[0]
            lines.append(
                f"Example: changed '{example['changed_token']}' to '{example['replacement_token']}' via {example['edit_type']}"
            )
            lines.append("")

        write_markdown(output_dir / "taxonomy_report.md", "Failure Taxonomy Report", lines)
