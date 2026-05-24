# Source this file; do not execute.
#
# Brings up SSH port-forwards to a remote WebArena host (or skip the tunnel
# entirely if your sites already listen on localhost) and exports the
# WA_* / site URLs the rest of the pipeline expects.
#
# Required (only if the WebArena sites are remote):
#   WEBARENA_HOST   user@host of the box running the docker stack
#   WEBARENA_KEY    path to an SSH private key for that host
#
# Skip the tunnel: export WEBARENA_SKIP_TUNNEL=1 before sourcing.

if [ -z "${WEBARENA_SKIP_TUNNEL:-}" ]; then
  : "${WEBARENA_HOST:?set WEBARENA_HOST=user@host (or export WEBARENA_SKIP_TUNNEL=1)}"
  : "${WEBARENA_KEY:?set WEBARENA_KEY=/path/to/ssh.pem}"

  ssh -i "${WEBARENA_KEY}" \
    -o Compression=yes \
    -o ServerAliveInterval=30 \
    -o TCPKeepAlive=yes \
    -L 7770:localhost:7770 \
    -L 7780:localhost:7780 \
    -L 9999:localhost:9999 \
    -L 8023:localhost:8023 \
    -L 3000:localhost:3000 \
    -L 8888:localhost:8888 \
    -L 4399:localhost:4399 \
    -N -f "${WEBARENA_HOST}" || echo "tunnel may already be up"
fi

export SHOPPING="http://localhost:7770"
export SHOPPING_ADMIN="http://localhost:7780/admin"
export REDDIT="http://localhost:9999"
export GITLAB="http://localhost:8023"
export MAP="http://localhost:3000"
export WIKIPEDIA="http://localhost:8888/wikipedia_en_all_maxi_2022-05"
export HOMEPAGE="http://localhost:4399"

export WA_SHOPPING="$SHOPPING"
export WA_SHOPPING_ADMIN="$SHOPPING_ADMIN"
export WA_REDDIT="$REDDIT"
export WA_GITLAB="$GITLAB"
export WA_MAP="$MAP"
export WA_WIKIPEDIA="$WIKIPEDIA"
export WA_HOMEPAGE="$HOMEPAGE"

echo "WebArena environment ready. Sites on localhost."
