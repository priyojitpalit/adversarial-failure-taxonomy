from aftax.config.schema import load_experiment_config
from aftax.core.pipeline import ExperimentPipeline


def test_pipeline_runs_and_collects_events() -> None:
    config = load_experiment_config("configs/sentiment_taxonomy.yaml")
    artifacts = ExperimentPipeline(config).run()
    assert artifacts.metrics.total_examples > 0
    assert artifacts.metrics.total_attack_attempts > 0
    assert artifacts.run_dir.exists()
