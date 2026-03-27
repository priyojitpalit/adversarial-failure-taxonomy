from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from aftax.attacks.registry import build_attack
from aftax.config.schema import ExperimentConfig
from aftax.core.experiment import ExperimentArtifacts, new_run_id
from aftax.data.dataset import CSVDataset
from aftax.eval.metrics import ExperimentMetrics
from aftax.features.extractor import FailureFeatureExtractor
from aftax.logging_system.jsonl import JsonlLogger
from aftax.models.registry import build_model
from aftax.storage.io import write_csv, write_json
from aftax.utils.paths import ensure_dir
from aftax.utils.seeds import set_global_seed
from aftax.utils.text import jaccard_similarity


class ExperimentPipeline:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.feature_extractor = FailureFeatureExtractor()

    def run(self) -> ExperimentArtifacts:
        set_global_seed(self.config.seed)
        run_id = new_run_id(self.config.name)
        run_dir = ensure_dir(Path(self.config.output_dir) / run_id)

        dataset = CSVDataset(
            self.config.dataset.path,
            self.config.dataset.text_column,
            self.config.dataset.label_column,
        ).load()
        model = build_model(self.config.model.name, self.config.model.params)
        attacks = [build_attack(item.name, item.params) for item in self.config.attacks]

        event_logger = JsonlLogger(run_dir / "attack_events.jsonl")
        failure_logger = JsonlLogger(run_dir / "failure_events.jsonl")

        all_events: list[dict[str, Any]] = []
        failure_records: list[dict[str, Any]] = []
        total_attempts = 0
        successful_attacks = 0
        total_score_delta = 0.0
        total_similarity = 0.0

        for example in dataset:
            original_pred = model.predict(example.text)
            for attack in attacks:
                for result in attack.generate(example.text):
                    total_attempts += 1
                    attacked_pred = model.predict(result.attacked_text)
                    success = original_pred.label != attacked_pred.label
                    similarity = jaccard_similarity(example.text, result.attacked_text)
                    event = {
                        "example_id": example.example_id,
                        "true_label": example.label,
                        "attack_name": result.attack_name,
                        "original_text": example.text,
                        "attacked_text": result.attacked_text,
                        "original_prediction": asdict(original_pred),
                        "attacked_prediction": asdict(attacked_pred),
                        "edits": [asdict(edit) for edit in result.edits],
                        "success": success,
                        "jaccard_similarity": similarity,
                    }
                    all_events.append(event)
                    if self.config.runtime.save_all_events:
                        event_logger.write(event)

                    total_score_delta += attacked_pred.score - original_pred.score
                    total_similarity += similarity

                    if success:
                        successful_attacks += 1
                        edit = result.edits[0]
                        failure = self.feature_extractor.extract(
                            example_id=example.example_id,
                            true_label=example.label,
                            attack_name=result.attack_name,
                            original_text=example.text,
                            attacked_text=result.attacked_text,
                            edit=edit,
                            original_label=original_pred.label,
                            attacked_label=attacked_pred.label,
                            original_score=original_pred.score,
                            attacked_score=attacked_pred.score,
                        )
                        failure_dict = failure.to_dict()
                        failure_records.append(failure_dict)
                        failure_logger.write(failure_dict)

        metrics = ExperimentMetrics(
            total_examples=len(dataset),
            total_attack_attempts=total_attempts,
            successful_attacks=successful_attacks,
            success_rate=(successful_attacks / total_attempts) if total_attempts else 0.0,
            average_score_delta=(total_score_delta / total_attempts) if total_attempts else 0.0,
            average_jaccard_similarity=(total_similarity / total_attempts) if total_attempts else 0.0,
        )

        write_json(run_dir / "experiment_summary.json", metrics.to_dict())
        write_json(
            run_dir / "config_snapshot.json",
            {
                "name": self.config.name,
                "seed": self.config.seed,
                "dataset": asdict(self.config.dataset),
                "model": asdict(self.config.model),
                "attacks": [asdict(a) for a in self.config.attacks],
                "runtime": asdict(self.config.runtime),
                "taxonomy": asdict(self.config.taxonomy),
            },
        )
        write_csv(run_dir / "failure_features.csv", failure_records)

        return ExperimentArtifacts(
            run_id=run_id,
            run_dir=run_dir,
            metrics=metrics,
            all_events=all_events,
            failure_records=failure_records,
        )
