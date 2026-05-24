# WebArena evaluation-harness patches

Upstream WebArena ships an evaluation harness with two issues that affect
our reported numbers:

1. `evaluation_harness/helper_functions.py` hardcodes the deprecated
   `gpt-4-1106-preview` model for fuzzy matching, so every fuzzy-judged
   episode silently scores 0.
2. `evaluation_harness/evaluators.py` does not support `|OR|` alternatives
   in `must_include`, and paginates wishlist URLs at 10 entries.
3. `test.raw.json` has a small number of annotation errors that, combined
   with the missing `|OR|` support, cause spurious 0-scores on shopping
   tasks.

This directory stores **only the patched files**, with the same relative
layout the eval harness expects. The patched files are:

```
evaluation_harness/__init__.py
evaluation_harness/evaluators.py
evaluation_harness/helper_functions.py
test.raw.json
```

See [docs/webarena_guide.md](../../docs/webarena_guide.md) for the full
rationale of each change.

## Applying the patches

Run [`scripts/setup_webarena.sh`](../../scripts/setup_webarena.sh) from the
repository root. It will:

1. Clone the upstream WebArena repository into `third_party/webarena/`.
2. Overlay the four files in this directory on top of the clone.

The resulting `third_party/webarena/` is then importable via the
`PYTHONPATH` shim used by all run scripts.
