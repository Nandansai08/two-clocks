#!/usr/bin/env bash
# Reproduce results/practice.json on a Colab T4 (one command, from the repo root).
set -euo pipefail
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python driver.py --inputs public-inputs.json --out results/practice.json
