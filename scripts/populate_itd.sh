#!/usr/bin/env bash
# Populate an Offline ITD from raw agent traces.
#
# Drives run_benchmark.py in --mode populate (no retrieval) over the given
# WebArena site(s) and writes the resulting Task / Trace / Step rows into
# itds/raw/<site>/<site>.db.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -z "${HOMEPAGE:-}" ]]; then
  source "${SCRIPT_DIR}/start_webarena.sh"
fi

export PYTHONPATH="${REPO_ROOT}/third_party:${PYTHONPATH:-}"
export TMPDIR="${TMPDIR:-${REPO_ROOT}/.tmp}"
mkdir -p "$TMPDIR"

PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-qwen72b}"
TEMPERATURE="${TEMPERATURE:-0.1}"
MAX_STEPS="${MAX_STEPS:-30}"
ITD_DIR="${ITD_DIR:-itds}"

SITES=("$@")
if [[ ${#SITES[@]} -eq 0 ]]; then
  SITES=(shopping shopping_admin reddit gitlab map)
fi

for site in "${SITES[@]}"; do
  echo "=== populating $site ==="
  "$PYTHON" experiments/run_benchmark.py \
    --mode populate \
    --maintenance offline \
    --site "$site" \
    --model "$MODEL" \
    --temperature "$TEMPERATURE" \
    --max-steps "$MAX_STEPS" \
    --subgoals-dir experiments/subgoals \
    --itd-path "${ITD_DIR}/raw/${site}/${site}.db"
done
