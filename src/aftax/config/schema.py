from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aftax.storage.io import read_yaml


@dataclass(slots=True)
class DatasetConfig:
    path: str
    text_column: str
    label_column: str


@dataclass(slots=True)
class ComponentConfig:
    name: str
    params: dict[str, Any]


@dataclass(slots=True)
class RuntimeConfig:
    fail_fast: bool
    save_all_events: bool


@dataclass(slots=True)
class TaxonomyConfig:
    min_failures_for_clustering: int
    n_clusters: int
    random_state: int


@dataclass(slots=True)
class ExperimentConfig:
    name: str
    seed: int
    output_dir: str
    dataset: DatasetConfig
    model: ComponentConfig
    attacks: list[ComponentConfig]
    runtime: RuntimeConfig
    taxonomy: TaxonomyConfig



def load_experiment_config(path: str) -> ExperimentConfig:
    raw = read_yaml(path)["experiment"]
    return ExperimentConfig(
        name=raw["name"],
        seed=int(raw["seed"]),
        output_dir=raw["output_dir"],
        dataset=DatasetConfig(**raw["dataset"]),
        model=ComponentConfig(name=raw["model"]["name"], params=raw["model"].get("params", {})),
        attacks=[
            ComponentConfig(name=item["name"], params=item.get("params", {}))
            for item in raw.get("attacks", [])
            if item.get("enabled", True)
        ],
        runtime=RuntimeConfig(**raw["runtime"]),
        taxonomy=TaxonomyConfig(**raw["taxonomy"]),
    )
