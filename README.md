# Interaction Trace Databases for Agent Experience Reuse

Reference implementation of **Interaction Trace Databases (ITD)** — a
structured database abstraction that stores agent experiences as persistent,
queryable objects under explicit lifecycle operators.

The four relations defined:

| Relation     | Columns |
| ------------ | ------- |
| `Task`       | `task_id, task_family, template_id, template_desc, task_desc, parent_task` |
| `Trace`      | `trace_id, task_id, actor, label, reward, horizon, quality_score, quality_category` |
| `Step`       | `trace_id, step_index, observation, action, output` |
| `Experience` | `exp_id, strategy, synthesizer, prompt, trace_ids, description` |

The two lifecycle operators:

- **Maintain(D, t, k)** — bounded storage: top-k per `(task_family, quality_category)`.
- **Retrieve(t, D, c, n)** — SimJoin: filter by category, exact template match,
  fall back to cosine similarity.

The three reuse strategies:

- **Examples** — raw retrieved traces injected as few-shot demonstrations.
- **Rules** — LLM-distilled `DO` / `DON'T` directives.
- **Reflections** — LLM-distilled strategic summary.

The two retrieval modes:

- **On-demand** — retrieve before every task.
- **Failure-triggered** — retrieve only after an unaided attempt fails.

## Repository layout

```
ITD/
├── src/
│   ├── itd/database.py           # ITDDatabase: 4-relation schema + Maintain + Retrieve
│   ├── itd/subgoal_matcher.py    # near_success_score 
│   ├── agents/react_agent.py     # vendored reasoning-bank BrowserGym agent 
│   ├── agents/__init__.py        # InjectedAgent subclass for Experience injection
│   └── clients/openrouter_client.py
│
├── experiments/
│   ├── run_benchmark.py          # single entry point (populate or evaluate)
│   ├── retrieval.py              # RetrieveAll wrapper
│   ├── synthesizer.py            # Rules / Reflections synthesis
│   ├── subgoals/                 # per-website milestone JSONs (near-success scoring)
│   └── offline_human/            # Offline-human ITD curation 
│
├── results/                      # aggregated CSVs produced by the run scripts
├── scripts/                      # shell orchestration
├── third_party/webarena_patches/  # patched eval-harness files (see scripts/setup_webarena.sh)
└── requirements.txt
```

## Setup

The full installation walkthrough (WebArena Docker stack, BrowserGym, LLM keys)
lives in the webarena repository. Quick version:

```bash
conda create -n itd python=3.10 -y && conda activate itd
pip install -r requirements.txt
playwright install chromium && playwright install-deps
scripts/setup_webarena.sh                # clone upstream WebArena + apply patches
```

Configure WebArena access (run the official Docker stack locally, or tunnel to
an existing host):

```bash
export WEBARENA_HOST=user@your-host
export WEBARENA_KEY=/path/to/ssh.pem
source scripts/start_webarena.sh          
export OPENROUTER_API_KEY=...            
```

### External artifacts required to reproduce

The repository ships with the per-site subgoal files and all code, but the
following large / licensed artifacts must be provided locally before any of
the populate / evaluate commands will produce numbers:

| Path                                             | What it is                                                          |
| ------------------------------------------------ | ------------------------------------------------------------------- |
| `third_party/webarena/`                          | Upstream WebArena clone with our patches overlaid; produced by `scripts/setup_webarena.sh`. |
| `itds/raw/<site>/<site>.db`                      | SQLite ITDs produced by `scripts/populate_itd.sh <site>`.           |
| `itds/offline/trajectories-*.zip`                | Playwright human traces (only needed for the offline-human study).  |
| `cache/llm_fuzzy/`, `cache/reflections/`, `cache/rules/` | LLM response caches (regenerated on first run; remove for a clean re-run). |
| `OPENROUTER_API_KEY` env var                     | OpenRouter key for `qwen/qwen-2.5-{7,72}b-instruct`.                |

A clean reproduction therefore consists of: (1) bring up WebArena, (2) run
`scripts/populate_itd.sh` for every site to build the raw ITDs, (3) run
`scripts/run_offline_grid.sh` / `scripts/run_online.sh` for the evaluation
matrix — the aggregated CSVs land under [`results/`](results).

Note: LLM inference at `temperature=0.1` is not bit-deterministic, so the
synthesized Rules / Reflections (and downstream task success scores) will be
within reported variance rather than identical across re-runs.

## Populating an ITD

The `--mode populate` path runs the agent without retrieval and inserts each
trace into the ITD with its computed `quality_score` and `quality_category`.

```bash
# Populate the Map ITD (109 tasks) with Qwen2.5-72B
MODEL=qwen72b scripts/populate_itd.sh map
```

The `near_success` category is computed from per-website milestone files in
[`experiments/subgoals/`](experiments/subgoals) (one JSON per WebArena split:
`shopping.json`, `shopping_admin.json`, `reddit.json`, `gitlab.json`,
`map.json`, `cross_site.json`). Point the runner at that directory:

```bash
python experiments/run_benchmark.py \
  --mode populate --site map --model qwen72b \
  --itd-path itds/raw/map/map.db \
  --subgoals-dir experiments/subgoals
```

## Reproducing the experiments

All experiments write their numbers to CSVs under [`results/`](results); each
section below lists the CSV(s) produced.

### Maintenance approaches × reuse strategies

```bash
scripts/run_offline_grid.sh         # evaluates against the pre-populated itds/raw/ (read-only)
scripts/run_online.sh               # evaluates while building itds/online/<site>_<fmt>.db on the fly

# Aggregate the two on-demand grids into Table-2 style CSVs:
bash scripts/aggregate_results.sh   # → results/itd_table_offline.csv
                                    # → results/itd_table_online.csv
```

### Failure-triggered retrieval

```bash
RETRIEVAL_MODE=failure_triggered scripts/run_offline_grid.sh
RETRIEVAL_MODE=failure_triggered scripts/run_online.sh

bash scripts/aggregate_results.sh   # also writes:
                                    # → results/itd_table_offline_failure_triggered.csv
                                    # → results/itd_table_online_failure_triggered.csv
```

`results/itd_cost_table.csv` reports prompt-token cost per strategy.

### Cross-agent experience transfer

```bash
# 1. Build the offline-human ITD on Map from the Playwright traces:
python experiments/offline_human/convert_traces_to_itd.py
python experiments/offline_human/llm_judge_traces.py
python experiments/offline_human/apply_llm_verdicts.py
python experiments/offline_human/split_itd_by_category.py
# -> itds/offline_human/map.db

# 2. Evaluate Qwen2.5-72B against each Map ITD for every reuse strategy
#    (re-uses scripts/run_offline_grid.sh under the hood):
SITES=map ITD_DIR=itds/offline_human scripts/run_offline_grid.sh   # human ITD
SITES=map ITD_DIR=itds              scripts/run_offline_grid.sh   # agent ITD

# 3. Project each DB into the per-strategy success CSV expected by the
#    cross-agent aggregator:
python experiments/aggregate_map_success.py \
    --itd-path itds/offline_human/map.db --schema human \
    --out results/offline_human_map_success.csv
python experiments/aggregate_map_success.py \
    --itd-path itds/raw/map/map.db --schema agent \
    --out results/offline_agent_map_success.csv

# 4. Combine the two regimes into one side-by-side table:
python experiments/aggregate_rq3_cross_agent_map.py
# → results/rq3_cross_agent_map.csv
```

### Cross-model experience transfer

```bash
# Qwen2.5-72B-built ITD evaluated by a Qwen2.5-7B agent on Map.
# Per-run JSON summaries are written under itds/transfer_map_runs/.
scripts/run_cross_agent_transfer.sh

python experiments/aggregate_rq5_transfer_map.py
# → results/rq5_transfer_map.csv
```

## Third-party code

- `src/agents/react_agent.py` is vendored from
  [google-research/reasoning-bank](https://github.com/google-research/reasoning-bank)
  (Apache 2.0).
- `third_party/webarena_patches/` contains four patched files for the
  upstream WebArena eval harness; `scripts/setup_webarena.sh` clones
  WebArena into `third_party/webarena/` and overlays them. The patches
  themselves are credited to the reasoning-bank code and paper; see [NOTICE](NOTICE) for exact provenance.
