#!/usr/bin/env bash
set -euo pipefail

python -m pip install -e .
aftax full --config configs/sentiment_taxonomy.yaml
