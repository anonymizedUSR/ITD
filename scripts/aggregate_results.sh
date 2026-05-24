#!/usr/bin/env bash
# Generate every CSV under results/ from the ITD .db files written by
# scripts/run_offline_grid.sh and scripts/run_online.sh.
#
# Usage:
#   bash scripts/aggregate_results.sh             # qwen72b, default itds dir
#   MODEL=qwen7b ITD_DIR=itds bash scripts/aggregate_results.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-qwen72b}"
ITD_DIR="${ITD_DIR:-itds}"
OUT="${OUT:-results}"

# Offline x {on_demand, failure_triggered}
"$PYTHON" experiments/aggregate_results.py \
    --maintenance offline --retrieval-mode on_demand \
    --model "$MODEL" --itd-dir "$ITD_DIR" \
    --out "${OUT}/itd_table_offline.csv"

"$PYTHON" experiments/aggregate_results.py \
    --maintenance offline --retrieval-mode failure_triggered \
    --model "$MODEL" --itd-dir "$ITD_DIR" \
    --out "${OUT}/itd_table_offline_failure_triggered.csv"

# Online x {on_demand, failure_triggered}
"$PYTHON" experiments/aggregate_results.py \
    --maintenance online --retrieval-mode on_demand \
    --model "$MODEL" --itd-dir "$ITD_DIR" \
    --out "${OUT}/itd_table_online.csv"

"$PYTHON" experiments/aggregate_results.py \
    --maintenance online --retrieval-mode failure_triggered \
    --model "$MODEL" --itd-dir "$ITD_DIR" \
    --out "${OUT}/itd_table_online_failure_triggered.csv"

# Cross-agent (offline-human vs offline-agent ITD on Map)
if [[ -f "${OUT}/offline_human_map_success.csv" \
   && -f "${OUT}/offline_agent_map_success.csv" ]]; then
  "$PYTHON" experiments/aggregate_rq3_cross_agent_map.py \
      --human "${OUT}/offline_human_map_success.csv" \
      --agent "${OUT}/offline_agent_map_success.csv" \
      --out   "${OUT}/rq3_cross_agent_map.csv"
fi

# Cross-model experience transfer (Qwen72B -> Qwen7B on Map)
if [[ -d "${ITD_DIR}/transfer_map_runs" ]]; then
  "$PYTHON" experiments/aggregate_rq5_transfer_map.py \
      --runs-dir "${ITD_DIR}/transfer_map_runs" \
      --out      "${OUT}/rq5_transfer_map.csv"
fi
