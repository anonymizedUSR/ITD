from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_PATH = REPO_ROOT / "third_party" / "webarena" / "test.raw.json"

REUSE = ["examples", "rules", "reflections", "all"]
REGIMES = [
    ("self",     "itd_qwen7b_{fmt}"),
    ("transfer", "itd_qwen72b_to_qwen7b_{fmt}"),
    ("online",   "itd_qwen7b_online_{fmt}"),
]


def load_map_tids() -> set[str]:
    if not TASKS_PATH.exists():
        return set()
    tasks = json.loads(TASKS_PATH.read_text())
    return {str(t["task_id"]) for t in tasks if t.get("sites") == ["map"]}


def collect_successes(run_dir: Path, single_site: set[str]) -> set[str]:
    """Union of successful Map task_ids across every summary JSON in run_dir."""
    out: set[str] = set()
    if not run_dir.exists():
        return out
    for jp in run_dir.glob("*.json"):
        data = json.loads(jp.read_text())
        for row in data.get("per_task", []):
            tid = str(row.get("task_id", "")).split(".")[-1]
            if single_site and tid not in single_site:
                continue
            if row.get("success"):
                out.add(tid)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "itds" /
                                              "transfer_map_runs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" /
                                         "rq5_transfer_map.csv"))
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    single_site = load_map_tids()
    total = len(single_site) if single_site else 0

    # successes[regime][fmt] -> set(task_ids)
    successes: dict[str, dict[str, set[str]]] = {r: {} for r, _ in REGIMES}
    for regime, pattern in REGIMES:
        for fmt in REUSE:
            successes[regime][fmt] = collect_successes(
                runs_dir / pattern.format(fmt=fmt), single_site
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "reuse_format",
            "self_good", "self_total", "self_sr_pct",
            "transfer_good", "transfer_total", "transfer_sr_pct",
            "online_good", "online_total", "online_sr_pct",
        ])
        for fmt in REUSE:
            row = [fmt]
            for regime, _ in REGIMES:
                n = len(successes[regime][fmt])
                row += [n, total, round(100.0 * n / total, 1) if total else 0.0]
            w.writerow(row)

        # any_of_4 oracle
        row = ["any_of_4"]
        for regime, _ in REGIMES:
            u: set[str] = set()
            for fmt in REUSE:
                u |= successes[regime][fmt]
            row += [len(u), total, round(100.0 * len(u) / total, 1)
                    if total else 0.0]
        w.writerow(row)

    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
