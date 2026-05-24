# Subgoals

 to compute
```
near_success_score(t) = |successful_subtasks(t)| / |subtasks(t)|
failure_score(t)      = 1 - near_success_score(t)
```
Each file is a JSON object keyed by `task_id`. Each entry has:

```json
{
  "task_id":  <int>,
  "intent":   "<WebArena natural-language intent>",
  "subgoals": [
    {"check_type": "url_contains" | "obs_contains" | "action_contains" | "action_verb",
     "check_value": "<string or list of strings>",
     "description": "<short human-readable description>"}
  ]
}
```

The four `check_type` values are exactly the ones consumed by the matcher.

| File                 | WebArena split |
| -------------------- | -------------- |
| `shopping.json`      | Shopping       |
| `shopping_admin.json`| CMS            |
| `reddit.json`        | Forum          |
| `gitlab.json`        | GitLab         |
| `map.json`           | Map            |
| `cross_site.json`    | Cross-site combinations |

Point `run_benchmark.py --subgoals-dir experiments/subgoals` at this directory
and it auto-selects the correct file from the active `--site` /
`--cross-site` flag.
