#!/usr/bin/env bash
# Run on the dev box. SSHs to the WebArena host, recreates the site container,
# then refreshes the auth cookies for that site.
#
# Usage: reset_site.sh <site>
#   site: gitlab | shopping | shopping_admin | reddit
#
# Requires WEBARENA_HOST and WEBARENA_KEY env vars (or will use the defaults
# from start_webarena.sh).
set -euo pipefail

SITE="${1:?usage: $0 <gitlab|shopping|shopping_admin|reddit>}"
: "${WEBARENA_HOST:?set WEBARENA_HOST=user@host}"
: "${WEBARENA_KEY:?set WEBARENA_KEY=/path/to/ssh.pem}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

REMOTE_SCRIPT="$SCRIPT_DIR/reset_site_remote.sh"
[[ -f "$REMOTE_SCRIPT" ]] || { echo "missing $REMOTE_SCRIPT"; exit 2; }

echo "[reset_site] $SITE: invoking remote reset on $WEBARENA_HOST"
ssh -i "$WEBARENA_KEY" -o StrictHostKeyChecking=no "$WEBARENA_HOST" "bash -s" "$SITE" < "$REMOTE_SCRIPT"

echo "[reset_site] $SITE: regenerating auth cookies"
# Source URLs (start_webarena.sh exports them).
# shellcheck disable=SC1091
source "$SCRIPT_DIR/start_webarena.sh" >/dev/null 2>&1 || true
export GITLAB="${GITLAB:-http://localhost:8023}"
export SHOPPING="${SHOPPING:-http://localhost:7770}"
export SHOPPING_ADMIN="${SHOPPING_ADMIN:-http://localhost:7780/admin}"
export REDDIT="${REDDIT:-http://localhost:9999}"
export WIKIPEDIA="${WIKIPEDIA:-http://localhost:8888/wikipedia_en_all_maxi_2022-05}"
export MAP="${MAP:-http://localhost:3000}"
export HOMEPAGE="${HOMEPAGE:-http://localhost:4399}"
export PYTHONPATH="$REPO_ROOT/third_party/webarena:$REPO_ROOT/third_party:${PYTHONPATH:-}"

PYTHON="${PYTHON:-python}"

# Remove only the stale combos that include this site, then regenerate
shopt -s nullglob
for f in "$REPO_ROOT/.auth/"*"${SITE}"*"_state.json" "$REPO_ROOT/.auth/${SITE}_state.json"; do
    [[ -e "$f" ]] && rm -f "$f"
done

"$PYTHON" -m browser_env.auto_login \
    --site_list "$SITE" \
    --auth_folder "$REPO_ROOT/.auth" 2>&1 | tail -3
rc=${PIPESTATUS[0]}
if [ $rc -ne 0 ]; then
    echo "[reset_site] $SITE: auto_login attempt 1 failed (rc=$rc); retrying after 10s"
    sleep 10
    "$PYTHON" -m browser_env.auto_login \
        --site_list "$SITE" \
        --auth_folder "$REPO_ROOT/.auth" 2>&1 | tail -10
    rc=${PIPESTATUS[0]}
    if [ $rc -ne 0 ]; then
        echo "[reset_site] $SITE: auto_login retry also failed (rc=$rc)"
        exit $rc
    fi
fi

echo "[reset_site] $SITE: done"
