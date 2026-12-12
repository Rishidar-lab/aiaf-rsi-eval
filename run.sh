#!/usr/bin/env bash
# Reproduce the full RSI alignment-drift experiment end-to-end.
# Requires a local ollama serving qwen2.5:7b (offline; no API keys, no cost).
set -euo pipefail
cd "$(dirname "$0")"
python3 src/rsi_experiment.py --tag full --rounds 7 --seeds 3 --opt-n 20 --held-n 20
python3 src/analyze.py --tag full
echo "Done. See figures/rsi_drift.png and results/full/summary_table.md"
