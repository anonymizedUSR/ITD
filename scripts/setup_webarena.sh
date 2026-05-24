#!/usr/bin/env bash
# Clone upstream WebArena into third_party/webarena/ and overlay the patched
# evaluation-harness files from third_party/webarena_patches/.
#
# Idempotent: re-running only re-applies the overlay.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${REPO_ROOT}/third_party/webarena"
PATCHES="${REPO_ROOT}/third_party/webarena_patches"
UPSTREAM_URL="${WEBARENA_UPSTREAM_URL:-https://github.com/web-arena-x/webarena.git}"
UPSTREAM_REF="${WEBARENA_UPSTREAM_REF:-main}"

if [[ ! -d "$PATCHES" ]]; then
  echo "ERROR: missing $PATCHES" >&2
  exit 1
fi

if [[ ! -d "$TARGET/.git" ]]; then
  echo "[setup_webarena] cloning $UPSTREAM_URL @ $UPSTREAM_REF -> $TARGET"
  git clone --depth 1 --branch "$UPSTREAM_REF" "$UPSTREAM_URL" "$TARGET"
else
  echo "[setup_webarena] $TARGET already cloned; skipping clone"
fi

echo "[setup_webarena] overlaying patched files"
cp -v "$PATCHES/evaluation_harness/__init__.py"        "$TARGET/evaluation_harness/__init__.py"
cp -v "$PATCHES/evaluation_harness/evaluators.py"      "$TARGET/evaluation_harness/evaluators.py"
cp -v "$PATCHES/evaluation_harness/helper_functions.py" "$TARGET/evaluation_harness/helper_functions.py"
cp -v "$PATCHES/test.raw.json"                          "$TARGET/test.raw.json"

echo "[setup_webarena] done. third_party/webarena/ is ready."
