#!/usr/bin/env bash
# Reproduce results/practice.json on a Colab T4 (one command; works from any directory).
set -euo pipefail
cd "$(dirname "$0")"
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python driver.py --inputs public-inputs.json --out results/practice.json
python summarize.py results/practice.json --out results/practice-summary.json
