#!/usr/bin/env bash
# Cross-agent experience transfer on WebArena Map.
#
# Drives Qwen2.5-7B on Map under three configurations:
#   (a) baseline      Qwen2.5-7B without any ITD
#   (b) self          Qwen2.5-7B + ITD populated by Qwen2.5-7B
#   (c) transfer      Qwen2.5-7B + ITD populated by Qwen2.5-72B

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
SITE="map"
MAX_STEPS="${MAX_STEPS:-30}"
FORMATS="${FORMATS:-examples rules reflections all}"
ITD_QWEN7B="${ITD_QWEN7B:-itds/raw/map_qwen7b.db}"
ITD_QWEN72B="${ITD_QWEN72B:-itds/raw/map_qwen72b.db}"
CONFIGS="${CONFIGS:-baseline self transfer}"

run_eval() {
  local name="$1"; shift
  echo "=== $name ==="
  "$PYTHON" experiments/run_benchmark.py \
    --mode evaluate \
    --maintenance offline \
    --site "$SITE" \
    --model qwen7b \
    --max-steps "$MAX_STEPS" \
    "$@"
}

for cfg in $CONFIGS; do
  case "$cfg" in
    baseline)
      run_eval "baseline_qwen7b"
      ;;
    self)
      for fmt in $FORMATS; do
        run_eval "itd_qwen7b_${fmt}" \
          --reuse-format "$fmt" \
          --itd-path "$ITD_QWEN7B"
      done
      ;;
    transfer)
      for fmt in $FORMATS; do
        run_eval "itd_qwen72b_to_qwen7b_${fmt}" \
          --reuse-format "$fmt" \
          --itd-path "$ITD_QWEN72B"
      done
      ;;
    *) echo "[warn] unknown config: $cfg" >&2 ;;
  esac
done
