from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_PATH = REPO_ROOT / "third_party" / "webarena" / "test.raw.json"

SITES = [
    ("shopping",       "Shopping",      187),
    ("shopping_admin", "CMS",           182),
    ("reddit",         "Forum",         106),
    ("gitlab",         "Gitlab",        180),
    ("map",            "Map",           109),
]
FORMATS = ["all", "examples", "rules", "reflections"]
FORMAT_LABELS = {
    "all":         "Combined",
    "examples":    "Examples",
    "rules":       "Rules",
    "reflections": "Reflections",
}


def load_site_tasks() -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    if not TASKS_PATH.exists():
        print(f"[warn] {TASKS_PATH} missing; cannot report task coverage",
              file=sys.stderr)
        return out
    tasks = json.load(open(TASKS_PATH))
    for t in tasks:
        sites = t.get("sites") or []
        if len(sites) != 1:
            continue  # cross-site handled separately
        out[sites[0]].add(str(t["task_id"]))
    return out


def collect_outcomes(db_path: Path, actor_pattern: str) -> dict[str, bool]:
    """Return {task_id: any_success} for traces matching actor LIKE pattern."""
    out: dict[str, bool] = {}
    if not db_path.exists():
        return out
    con = sqlite3.connect(str(db_path))
    cur = con.execute(
        "SELECT task_id, label FROM Trace WHERE actor LIKE ?",
        (actor_pattern,),
    )
    for task_id, label in cur:
        tid = str(task_id)
        out[tid] = out.get(tid, False) or (label == "success")
    con.close()
    return out


def db_path_for(maintenance: str, site: str, fmt: str,
                itd_dir: Path) -> Path:
    if maintenance == "offline":
        return itd_dir / "raw" / site / f"{site}.db"
    return itd_dir / "online" / f"{site}_{fmt}.db"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maintenance", choices=("offline", "online"),
                    required=True)
    ap.add_argument("--retrieval-mode",
                    choices=("on_demand", "failure_triggered"),
                    required=True)
    ap.add_argument("--model", default="qwen72b",
                    help="Model alias used in the actor string.")
    ap.add_argument("--itd-dir", default=str(REPO_ROOT / "itds"))
    ap.add_argument("--out", required=True,
                    help="Output CSV path.")
    args = ap.parse_args()

    itd_dir = Path(args.itd_dir)
    site_tasks = load_site_tasks()

    rows: dict[str, dict[str, str]] = {f: {} for f in FORMATS}

    for site_key, site_label, expected in SITES:
        wanted = site_tasks.get(site_key, set())
        if wanted and len(wanted) != expected:
            print(
                f"[warn] {site_label}: task list has {len(wanted)} single-site "
                f"entries, expected {expected}",
                file=sys.stderr,
            )

        for fmt in FORMATS:
            db = db_path_for(args.maintenance, site_key, fmt, itd_dir)
            pat = (f"eval-{args.maintenance}-{args.retrieval_mode}-"
                   f"{fmt}-{args.model}")
            outcomes = collect_outcomes(db, pat)
            n_succ = sum(1 for v in outcomes.values() if v)
            n_total = len(wanted) if wanted else len(outcomes)
            sr = (n_succ / n_total * 100.0) if n_total else 0.0
            cell = f"{sr:.1f}% ({n_succ}/{n_total})"
            run_set = set(outcomes.keys()) & wanted if wanted else set()
            if wanted and len(run_set) < n_total:
                cell += f" [run {len(run_set)}]"
            rows[fmt][site_label] = cell

    site_labels = [s[1] for s in SITES]
    for fmt in FORMATS:
        srs = [float(rows[fmt][lbl].split("%")[0]) for lbl in site_labels]
        rows[fmt]["Average"] = f"{sum(srs)/len(srs):.1f}%"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Strategy"] + site_labels + ["Average"])
        for fmt in FORMATS:
            w.writerow(
                [FORMAT_LABELS[fmt]]
                + [rows[fmt][lbl] for lbl in site_labels]
                + [rows[fmt]["Average"]]
            )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
