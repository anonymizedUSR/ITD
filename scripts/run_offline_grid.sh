#!/usr/bin/env bash
# Offline maintenance × reuse-strategy grid.
#
# For each site and each reuse strategy, runs run_benchmark.py in
# --mode evaluate --maintenance offline against a pre-populated ITD.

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
ITD_DIR="${ITD_DIR:-itds}"
RETRIEVAL_MODE="${RETRIEVAL_MODE:-on_demand}"

for site in $SITES; do
  itd_path="${ITD_DIR}/raw/${site}/${site}.db"
  if [[ ! -e "$itd_path" ]]; then
    echo "[skip] $site (no ITD at $itd_path; run populate_itd.sh first)"
    continue
  fi
  for fmt in $FORMATS; do
    echo "=== site=$site format=$fmt mode=$RETRIEVAL_MODE ==="
    "$PYTHON" experiments/run_benchmark.py \
      --mode evaluate \
      --maintenance offline \
      --retrieval-mode "$RETRIEVAL_MODE" \
      --reuse-format "$fmt" \
      --site "$site" \
      --model "$MODEL" \
      --actor "eval-offline-${RETRIEVAL_MODE}-${fmt}-${MODEL}" \
      --subgoals-dir experiments/subgoals \
      --itd-path "$itd_path"
  done
done
