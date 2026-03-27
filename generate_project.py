from pathlib import Path
import textwrap

root = Path('/mnt/data/adversarial-failure-taxonomy')
files = {}

def add(path, content):
    files[path] = textwrap.dedent(content).lstrip('\n')

add('pyproject.toml', '''
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "adversarial-failure-taxonomy"
version = "0.1.0"
description = "Research-grade framework for adversarial failure taxonomy construction over text classifiers."
readme = "README.md"
requires-python = ">=3.10"
license = {text = "MIT"}
authors = [
  {name = "Priyojit Palit"}
]
dependencies = [
  "pandas>=2.1.0",
  "numpy>=1.26.0",
  "PyYAML>=6.0.1",
  "scikit-learn>=1.4.0"
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0.0",
  "pytest-cov>=5.0.0",
  "ruff>=0.4.0",
  "mypy>=1.9.0"
]

[project.scripts]
aftax = "aftax.cli:main"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.mypy]
python_version = "3.10"
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true
ignore_missing_imports = true
''')

add('.gitignore', '''
__pycache__/
*.pyc
.pytest_cache/
.mypy_cache/
.ruff_cache/
.venv/
outputs/**
!outputs/.gitkeep
*.log
.DS_Store
''')

add('README.md', '''
# Adversarial Failure Taxonomy

Adversarial Failure Taxonomy is a modular Python framework for discovering, clustering, and labeling model failures induced by text perturbation attacks. The system is designed to support reproducible robustness experiments, large-scale attack trace collection, and post hoc construction of interpretable failure taxonomies.

## Research Objectives

This repository addresses a research question that is adjacent to, but distinct from, standard adversarial evaluation:

> When a text classifier fails under perturbation, what kind of failure is it?

Rather than stopping at attack success rate, the framework captures stepwise transformations, token-level metadata, instability metrics, and derived linguistic features, then builds a taxonomy over failure cases using unsupervised clustering and rule-based cluster naming.

## Core Capabilities

- Configuration-driven experiment execution
- Pluggable attack modules and model adapters
- Structured JSONL event logging
- Failure-only feature extraction pipeline
- Cluster construction over adversarial traces
- Automatic cluster labeling based on dominant feature signatures
- Reproducible outputs, reports, and taxonomy artifacts

## Repository Layout

```text
adversarial-failure-taxonomy/
├── configs/
├── data/
│   └── samples/
├── outputs/
├── scripts/
├── src/
│   └── aftax/
│       ├── attacks/
│       ├── config/
│       ├── core/
│       ├── data/
│       ├── eval/
│       ├── features/
│       ├── logging_system/
│       ├── models/
│       ├── reports/
│       ├── storage/
│       ├── taxonomy/
│       └── utils/
└── tests/
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

Run a complete experiment:

```bash
aftax run --config configs/sentiment_taxonomy.yaml
```

Build a taxonomy from a previous run:

```bash
aftax taxonomy --config configs/sentiment_taxonomy.yaml --run-id latest
```

Generate both experiment outputs and taxonomy artifacts in one pass:

```bash
aftax full --config configs/sentiment_taxonomy.yaml
```

## Experiment Outputs

A standard run produces:

- `attack_events.jsonl` — full attack trace records
- `failure_events.jsonl` — failures only
- `experiment_summary.json` — aggregate metrics
- `failure_features.csv` — vectorizable feature table
- `taxonomy_assignments.csv` — cluster assignments
- `taxonomy_report.md` — interpretable taxonomy narrative

## Default Demonstration Setup

The sample configuration uses a lexicon-based sentiment model with multiple perturbation operators:

- synonym substitution
- negation rewrite
- noise injection

This baseline is intentionally transparent so that failure mechanisms remain easy to inspect. The framework is built so additional adapters can be added for neural models and external inference APIs.

## Extension Points

### Add a new model

Implement `BaseTextModel` and register it in `aftax.models.registry`.

### Add a new attack

Implement `BaseAttack` and register it in `aftax.attacks.registry`.

### Add a new taxonomy encoder

Implement an encoder that converts raw failure records into a tabular feature representation suitable for clustering.

## Reproducibility

The framework records seed values, configuration snapshots, attack metadata, raw predictions, transformed text, and cluster construction parameters under each run directory.

## License

MIT
''')

add('configs/sentiment_taxonomy.yaml', '''
experiment:
  name: sentiment_failure_taxonomy
  seed: 7
  output_dir: outputs
  dataset:
    path: data/samples/sentiment.csv
    text_column: text
    label_column: label
  model:
    name: keyword_sentiment
    params:
      positive_threshold: 1
      negative_threshold: -1
  attacks:
    - name: synonym_substitution
      enabled: true
      params:
        max_changes: 2
        preserve_length: false
    - name: negation_rewrite
      enabled: true
      params:
        max_changes: 1
    - name: character_noise
      enabled: true
      params:
        max_changes: 1
  runtime:
    fail_fast: false
    save_all_events: true
  taxonomy:
    min_failures_for_clustering: 4
    n_clusters: 3
    random_state: 7
''')

add('data/samples/sentiment.csv', '''
text,label
I loved the cinematography and the performances were excellent,positive
The plot was dull and the pacing was painfully slow,negative
The service was not bad and the staff remained helpful,positive
I would never recommend this product to anyone,negative
This update is surprisingly good for such an old device,positive
The battery life is terrible and the camera is disappointing,negative
The meal was fine but not memorable,negative
What looked promising turned out to be an excellent surprise,positive
The design is clean and the interface feels intuitive,positive
The app crashes often and the experience is frustrating,negative
The lecture was not boring and actually quite engaging,positive
The book is poor and the ending makes no sense,negative
''')

add('src/aftax/__init__.py', '''
__all__ = ["__version__"]
__version__ = "0.1.0"
''')

add('src/aftax/utils/paths.py', '''
from __future__ import annotations

from pathlib import Path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_run_dir(base_dir: Path) -> Path:
    runs = sorted([p for p in base_dir.iterdir() if p.is_dir()])
    if not runs:
        raise FileNotFoundError(f"No run directories found under {base_dir}")
    return runs[-1]
''')

add('src/aftax/utils/seeds.py', '''
from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
''')

add('src/aftax/utils/text.py', '''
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
''')

add('src/aftax/data/models.py', '''
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class TextExample:
    example_id: str
    text: str
    label: str
    metadata: dict[str, Any] = field(default_factory=dict)
''')

add('src/aftax/data/dataset.py', '''
from __future__ import annotations

from pathlib import Path

import pandas as pd

from aftax.data.models import TextExample


class CSVDataset:
    def __init__(self, path: str | Path, text_column: str, label_column: str) -> None:
        self.path = Path(path)
        self.text_column = text_column
        self.label_column = label_column

    def load(self) -> list[TextExample]:
        frame = pd.read_csv(self.path)
        examples: list[TextExample] = []
        for idx, row in frame.iterrows():
            examples.append(
                TextExample(
                    example_id=str(idx),
                    text=str(row[self.text_column]),
                    label=str(row[self.label_column]),
                )
            )
        return examples
''')

add('src/aftax/models/base.py', '''
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ModelPrediction:
    label: str
    score: float
    probabilities: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseTextModel(ABC):
    @abstractmethod
    def predict(self, text: str) -> ModelPrediction:
        raise NotImplementedError
''')

add('src/aftax/models/keyword_baseline.py', '''
from __future__ import annotations

from aftax.models.base import BaseTextModel, ModelPrediction
from aftax.utils.text import tokenize


class KeywordSentimentModel(BaseTextModel):
    POSITIVE = {
        "good", "great", "excellent", "helpful", "intuitive", "clean", "engaging",
        "love", "loved", "surprisingly", "surprise", "promising", "fine"
    }
    NEGATIVE = {
        "bad", "poor", "dull", "slow", "terrible", "disappointing", "crashes",
        "frustrating", "boring", "never", "no", "awful", "painfully"
    }

    def __init__(self, positive_threshold: int = 1, negative_threshold: int = -1) -> None:
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold

    def predict(self, text: str) -> ModelPrediction:
        tokens = tokenize(text)
        score = 0
        negation_window = 0

        for token in tokens:
            if token in {"not", "never", "no"} or token.endswith("n't"):
                negation_window = 2
                score -= 1
                continue

            weight = 0
            if token in self.POSITIVE:
                weight = 1
            elif token in self.NEGATIVE:
                weight = -1

            if negation_window > 0:
                weight *= -1
                negation_window -= 1

            score += weight

        if score >= self.positive_threshold:
            label = "positive"
        elif score <= self.negative_threshold:
            label = "negative"
        else:
            label = "negative"

        total = max(abs(score), 1)
        pos_prob = max(score, 0) / total if score >= 0 else 1 / (total + 1)
        neg_prob = max(-score, 0) / total if score < 0 else 1 / (total + 1)

        return ModelPrediction(
            label=label,
            score=float(score),
            probabilities={"positive": float(pos_prob), "negative": float(neg_prob)},
            metadata={"token_count": len(tokens)},
        )
''')

add('src/aftax/models/registry.py', '''
from __future__ import annotations

from typing import Any

from aftax.models.base import BaseTextModel
from aftax.models.keyword_baseline import KeywordSentimentModel


MODEL_REGISTRY = {
    "keyword_sentiment": KeywordSentimentModel,
}


def build_model(name: str, params: dict[str, Any]) -> BaseTextModel:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model: {name}")
    return MODEL_REGISTRY[name](**params)
''')

add('src/aftax/attacks/base.py', '''
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class AttackEdit:
    source_token: str
    target_token: str
    position: int
    edit_type: str


@dataclass(slots=True)
class AttackResult:
    attack_name: str
    original_text: str
    attacked_text: str
    edits: list[AttackEdit]
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAttack(ABC):
    @abstractmethod
    def generate(self, text: str) -> list[AttackResult]:
        raise NotImplementedError
''')

add('src/aftax/attacks/synonym.py', '''
from __future__ import annotations

from aftax.attacks.base import AttackEdit, AttackResult, BaseAttack
from aftax.utils.text import detokenized_join, tokenize


class SynonymSubstitutionAttack(BaseAttack):
    SYNONYMS = {
        "good": ["nice", "pleasant"],
        "excellent": ["superb", "outstanding"],
        "helpful": ["useful", "supportive"],
        "bad": ["poor", "subpar"],
        "poor": ["bad", "weak"],
        "dull": ["flat", "boring"],
        "boring": ["dull", "tedious"],
        "great": ["strong", "excellent"],
        "clean": ["neat", "plain"],
        "intuitive": ["simple", "obvious"],
    }

    def __init__(self, max_changes: int = 2, preserve_length: bool = False) -> None:
        self.max_changes = max_changes
        self.preserve_length = preserve_length

    def generate(self, text: str) -> list[AttackResult]:
        tokens = tokenize(text)
        results: list[AttackResult] = []
        changes = 0
        for idx, token in enumerate(tokens):
            if token not in self.SYNONYMS:
                continue
            for candidate in self.SYNONYMS[token]:
                if self.preserve_length and len(candidate) != len(token):
                    continue
                edited = tokens.copy()
                edited[idx] = candidate
                results.append(
                    AttackResult(
                        attack_name="synonym_substitution",
                        original_text=text,
                        attacked_text=detokenized_join(edited),
                        edits=[AttackEdit(token, candidate, idx, "synonym")],
                        metadata={"change_count": 1},
                    )
                )
                changes += 1
                if changes >= self.max_changes:
                    return results
        return results
''')

add('src/aftax/attacks/noise.py', '''
from __future__ import annotations

from aftax.attacks.base import AttackEdit, AttackResult, BaseAttack
from aftax.utils.text import detokenized_join, tokenize


class CharacterNoiseAttack(BaseAttack):
    def __init__(self, max_changes: int = 1) -> None:
        self.max_changes = max_changes

    def generate(self, text: str) -> list[AttackResult]:
        tokens = tokenize(text)
        results: list[AttackResult] = []
        changes = 0
        for idx, token in enumerate(tokens):
            if len(token) < 4:
                continue
            noisy = token[:-1] + token[-1].upper().lower()
            swapped = token[:-2] + token[-1] + token[-2] if len(token) >= 5 else token
            if swapped != token:
                edited = tokens.copy()
                edited[idx] = swapped
                results.append(
                    AttackResult(
                        attack_name="character_noise",
                        original_text=text,
                        attacked_text=detokenized_join(edited),
                        edits=[AttackEdit(token, swapped, idx, "character_swap")],
                        metadata={"change_count": 1},
                    )
                )
                changes += 1
            if changes >= self.max_changes:
                break
        return results
''')

add('src/aftax/attacks/negation.py', '''
from __future__ import annotations

from aftax.attacks.base import AttackEdit, AttackResult, BaseAttack
from aftax.utils.text import detokenized_join, tokenize


class NegationRewriteAttack(BaseAttack):
    def __init__(self, max_changes: int = 1) -> None:
        self.max_changes = max_changes

    def generate(self, text: str) -> list[AttackResult]:
        tokens = tokenize(text)
        results: list[AttackResult] = []

        if "not" in tokens:
            idx = tokens.index("not")
            edited = [t for i, t in enumerate(tokens) if i != idx]
            results.append(
                AttackResult(
                    attack_name="negation_rewrite",
                    original_text=text,
                    attacked_text=detokenized_join(edited),
                    edits=[AttackEdit("not", "", idx, "negation_drop")],
                    metadata={"change_count": 1},
                )
            )
            return results

        for idx, token in enumerate(tokens):
            if token in {"good", "bad", "boring", "helpful", "engaging", "poor"}:
                edited = tokens.copy()
                edited.insert(idx, "not")
                results.append(
                    AttackResult(
                        attack_name="negation_rewrite",
                        original_text=text,
                        attacked_text=detokenized_join(edited),
                        edits=[AttackEdit("", "not", idx, "negation_insert")],
                        metadata={"change_count": 1},
                    )
                )
                break
        return results[: self.max_changes]
''')

add('src/aftax/attacks/registry.py', '''
from __future__ import annotations

from typing import Any

from aftax.attacks.base import BaseAttack
from aftax.attacks.negation import NegationRewriteAttack
from aftax.attacks.noise import CharacterNoiseAttack
from aftax.attacks.synonym import SynonymSubstitutionAttack


ATTACK_REGISTRY = {
    "synonym_substitution": SynonymSubstitutionAttack,
    "negation_rewrite": NegationRewriteAttack,
    "character_noise": CharacterNoiseAttack,
}


def build_attack(name: str, params: dict[str, Any]) -> BaseAttack:
    if name not in ATTACK_REGISTRY:
        raise KeyError(f"Unknown attack: {name}")
    return ATTACK_REGISTRY[name](**params)
''')

add('src/aftax/eval/metrics.py', '''
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(slots=True)
class ExperimentMetrics:
    total_examples: int
    total_attack_attempts: int
    successful_attacks: int
    success_rate: float
    average_score_delta: float
    average_jaccard_similarity: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)
''')

add('src/aftax/features/linguistics.py', '''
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
''')

add('src/aftax/features/extractor.py', '''
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from aftax.attacks.base import AttackEdit
from aftax.features.linguistics import infer_pos, lexical_polarity, sentence_has_polarity_conflict
from aftax.utils.text import contains_negation, jaccard_similarity, tokenize


@dataclass(slots=True)
class FailureFeatureRecord:
    example_id: str
    attack_name: str
    true_label: str
    original_label: str
    attacked_label: str
    original_score: float
    attacked_score: float
    score_delta: float
    jaccard_similarity: float
    token_count_original: int
    token_count_attacked: int
    changed_token: str
    replacement_token: str
    edit_type: str
    edit_position: int
    edit_position_ratio: float
    changed_token_pos: str
    replacement_token_pos: str
    changed_token_polarity: int
    replacement_token_polarity: int
    original_has_negation: int
    attacked_has_negation: int
    polarity_conflict_original: int
    polarity_conflict_attacked: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FailureFeatureExtractor:
    def extract(
        self,
        *,
        example_id: str,
        true_label: str,
        attack_name: str,
        original_text: str,
        attacked_text: str,
        edit: AttackEdit,
        original_label: str,
        attacked_label: str,
        original_score: float,
        attacked_score: float,
    ) -> FailureFeatureRecord:
        original_tokens = tokenize(original_text)
        attacked_tokens = tokenize(attacked_text)
        denom = max(len(original_tokens), 1)
        return FailureFeatureRecord(
            example_id=example_id,
            attack_name=attack_name,
            true_label=true_label,
            original_label=original_label,
            attacked_label=attacked_label,
            original_score=original_score,
            attacked_score=attacked_score,
            score_delta=attacked_score - original_score,
            jaccard_similarity=jaccard_similarity(original_text, attacked_text),
            token_count_original=len(original_tokens),
            token_count_attacked=len(attacked_tokens),
            changed_token=edit.source_token,
            replacement_token=edit.target_token,
            edit_type=edit.edit_type,
            edit_position=edit.position,
            edit_position_ratio=edit.position / denom,
            changed_token_pos=infer_pos(edit.source_token) if edit.source_token else "NONE",
            replacement_token_pos=infer_pos(edit.target_token) if edit.target_token else "NONE",
            changed_token_polarity=lexical_polarity(edit.source_token),
            replacement_token_polarity=lexical_polarity(edit.target_token),
            original_has_negation=int(contains_negation(original_text)),
            attacked_has_negation=int(contains_negation(attacked_text)),
            polarity_conflict_original=int(sentence_has_polarity_conflict(original_text)),
            polarity_conflict_attacked=int(sentence_has_polarity_conflict(attacked_text)),
        )
''')

add('src/aftax/logging_system/jsonl.py', '''
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JsonlLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
''')

add('src/aftax/storage/io.py', '''
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
''')

add('src/aftax/config/schema.py', '''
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
''')

add('src/aftax/reports/render.py', '''
from __future__ import annotations

from pathlib import Path
from typing import Iterable


def write_markdown(path: str | Path, title: str, lines: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {title}\n\n")
        for line in lines:
            handle.write(line.rstrip() + "\n")
''')

add('src/aftax/taxonomy/encoder.py', '''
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
''')

add('src/aftax/taxonomy/clusterer.py', '''
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from aftax.taxonomy.encoder import EncodedFailures


@dataclass(slots=True)
class ClusterResult:
    labels: np.ndarray
    centroids: np.ndarray


class FailureClusterer:
    def __init__(self, n_clusters: int, random_state: int) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state

    def cluster(self, encoded: EncodedFailures) -> ClusterResult:
        model = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        labels = model.fit_predict(encoded.matrix)
        return ClusterResult(labels=labels, centroids=model.cluster_centers_)
''')

add('src/aftax/taxonomy/labeler.py', '''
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
''')

add('src/aftax/taxonomy/reporter.py', '''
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
''')

add('src/aftax/core/experiment.py', '''
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from aftax.eval.metrics import ExperimentMetrics


@dataclass(slots=True)
class ExperimentArtifacts:
    run_id: str
    run_dir: Path
    metrics: ExperimentMetrics
    all_events: list[dict[str, Any]]
    failure_records: list[dict[str, Any]]


def new_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
''')

add('src/aftax/core/pipeline.py', '''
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
''')

add('src/aftax/core/taxonomy_runner.py', '''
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
''')

add('src/aftax/cli.py', '''
from __future__ import annotations

import argparse

from aftax.config.schema import load_experiment_config
from aftax.core.pipeline import ExperimentPipeline
from aftax.core.taxonomy_runner import TaxonomyRunner



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aftax")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", required=True)

    taxonomy_parser = subparsers.add_parser("taxonomy")
    taxonomy_parser.add_argument("--config", required=True)
    taxonomy_parser.add_argument("--run-id", default="latest")

    full_parser = subparsers.add_parser("full")
    full_parser.add_argument("--config", required=True)

    return parser



def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_experiment_config(args.config)

    if args.command == "run":
        ExperimentPipeline(config).run()
    elif args.command == "taxonomy":
        TaxonomyRunner(config).run(run_id=args.run_id)
    elif args.command == "full":
        artifacts = ExperimentPipeline(config).run()
        TaxonomyRunner(config).run(run_id=artifacts.run_id)
    else:
        parser.error("Unknown command")


if __name__ == "__main__":
    main()
''')

add('scripts/run_full_demo.sh', '''
#!/usr/bin/env bash
set -euo pipefail

python -m pip install -e .
aftax full --config configs/sentiment_taxonomy.yaml
''')

add('outputs/.gitkeep', '')

add('tests/test_attacks.py', '''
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
''')

add('tests/test_pipeline.py', '''
from aftax.config.schema import load_experiment_config
from aftax.core.pipeline import ExperimentPipeline


def test_pipeline_runs_and_collects_events() -> None:
    config = load_experiment_config("configs/sentiment_taxonomy.yaml")
    artifacts = ExperimentPipeline(config).run()
    assert artifacts.metrics.total_examples > 0
    assert artifacts.metrics.total_attack_attempts > 0
    assert artifacts.run_dir.exists()
''')

for relative_path, content in files.items():
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')

print(f"Wrote {len(files)} files")
