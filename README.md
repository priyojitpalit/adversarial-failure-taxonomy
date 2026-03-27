# Adversarial Failure Taxonomy

Adversarial Failure Taxonomy is a Python framework for running controlled text perturbation experiments and organizing model failures into interpretable categories.

Instead of only measuring whether an attack succeeds, the system focuses on what kind of failure occurs. Each run collects detailed traces of how inputs are modified, identifies prediction failures, extracts structured features, and groups those failures into clusters that can be inspected and labeled.

The goal is to move beyond aggregate robustness metrics and make model weaknesses explicit.

## What it does

The pipeline runs in stages:

1. Apply perturbations (synonym changes, negation edits, noise)
2. Record model behavior on each step
3. Identify cases where predictions change
4. Extract features from those failures
5. Cluster failures into groups
6. Generate a taxonomy report

Each run produces a self-contained folder with all intermediate artifacts and final results.

## Running the project

Set up the environment:

python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]

Run a full experiment:

aftax full --config configs/sentiment_taxonomy.yaml

Outputs will be written to:

outputs/

## Example result

A sample run is included in:

outputs/sentiment_failure_taxonomy_final/

From that run, two dominant failure types appear:

- lexical substitutions (e.g., “bad” → “subpar”) causing large prediction changes  
- negation handling errors where small edits flip model decisions  

These patterns suggest the model is relying more on surface-level cues than stable semantic structure.

## Output files

A full run generates:

- attack_events.jsonl
- failure_events.jsonl
- failure_features.csv
- experiment_summary.json
- taxonomy_assignments.csv
- taxonomy_report.md

Each run is timestamped and reproducible.

## Reproducibility

Running the same configuration multiple times produces identical taxonomy results. This is expected and ensures that clustering and feature extraction are deterministic.

## Extending the system

You can extend the framework by:

- adding new models (see aftax.models)
- adding new attacks (see aftax.attacks)
- modifying feature extraction or clustering logic

The system is designed so components can be swapped without changing the overall pipeline.

## Notes

The default setup uses a simple sentiment model so that failure behavior is easy to interpret. The same pipeline can be applied to more complex models with minimal changes.