#!/usr/bin/env bash
# Online maintenance grid.
#
# Drives run_benchmark.py in --maintenance online; the ITD starts empty and
# each new trace passes through the Maintain operator.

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
SITES="${SITES:-shopping shopping_admin reddit gitlab map}"
FORMATS="${FORMATS:-examples rules reflections all}"
K="${K:-3}"
ITD_DIR="${ITD_DIR:-itds/online}"
RETRIEVAL_MODE="${RETRIEVAL_MODE:-on_demand}"

for site in $SITES; do
  for fmt in $FORMATS; do
    echo "=== site=$site format=$fmt mode=$RETRIEVAL_MODE ==="
    "$PYTHON" experiments/run_benchmark.py \
      --mode evaluate \
      --maintenance online \
      --retrieval-mode "$RETRIEVAL_MODE" \
      --reuse-format "$fmt" \
      --site "$site" \
      --model "$MODEL" \
      --k "$K" \
      --actor "eval-online-${RETRIEVAL_MODE}-${fmt}-${MODEL}" \
      --subgoals-dir experiments/subgoals \
      --itd-path "${ITD_DIR}/${site}_${fmt}.db"
  done
done
