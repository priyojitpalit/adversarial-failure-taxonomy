from __future__ import annotations

from pathlib import Path

import pandas as pd

from aftax.config.schema import ExperimentConfig
from aftax.reports.render import write_markdown
from aftax.taxonomy.clusterer import FailureClusterer
from aftax.taxonomy.encoder import FailureEncoder
from aftax.taxonomy.labeler import ClusterLabeler
from aftax.taxonomy.reporter import TaxonomyReporter
from aftax.utils.paths import latest_run_dir


class TaxonomyRunner:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config

    def run(self, run_id: str = "latest") -> Path:
        base_dir = Path(self.config.output_dir)
        run_dir = latest_run_dir(base_dir) if run_id == "latest" else base_dir / run_id
        failure_path = run_dir / "failure_features.csv"
        frame = pd.read_csv(failure_path)

        if len(frame) < self.config.taxonomy.min_failures_for_clustering:
            write_markdown(
                run_dir / "taxonomy_report.md",
                "Failure Taxonomy Report",
                [
                    "Insufficient failure count for clustering.",
                    f"Observed failures: {len(frame)}",
                    f"Minimum required: {self.config.taxonomy.min_failures_for_clustering}",
                ],
            )
            return run_dir

        records = frame.to_dict(orient="records")
        encoded = FailureEncoder().encode(records)
        cluster_result = FailureClusterer(
            n_clusters=self.config.taxonomy.n_clusters,
            random_state=self.config.taxonomy.random_state,
        ).cluster(encoded)
        assignments = encoded.frame.copy()
        assignments["cluster_id"] = cluster_result.labels
        cluster_names = ClusterLabeler().label_clusters(assignments)
        TaxonomyReporter().write(run_dir, assignments, cluster_names)
        return run_dir
