from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

FORMATS = ["examples", "rules", "reflections", "all"]


def collect(db_path: Path, actor: str) -> tuple[int, int]:
    if not db_path.exists():
        raise SystemExit(f"DB not found: {db_path}")
    con = sqlite3.connect(str(db_path))
    rows = con.execute(
        "SELECT task_id, label FROM Trace WHERE actor = ?",
        (actor,),
    ).fetchall()
    con.close()
    per_task: dict[str, bool] = {}
    for tid, label in rows:
        per_task[tid] = per_task.get(tid, False) or (label == "success")
    return sum(1 for v in per_task.values() if v), len(per_task)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--itd-path", required=True)
    ap.add_argument("--actor-prefix", default="eval-offline-on_demand",
                    help="Actor prefix used at eval time.")
    ap.add_argument("--model", default="qwen72b")
    ap.add_argument("--schema", choices=("human", "agent"), default="human",
                    help="'human' -> compact 4-column schema; "
                         "'agent' -> 6-column schema with site/run.")
    ap.add_argument("--site", default="map")
    ap.add_argument("--run", default="map_qwen72b")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    db = Path(args.itd_path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        if args.schema == "human":
            w.writerow(["format", "n_tasks", "n_success", "success_rate"])
        else:
            w.writerow(["site", "run", "format", "tasks",
                        "successes", "success_rate"])
        for fmt in FORMATS:
            actor = f"{args.actor_prefix}-{fmt}-{args.model}"
            n_succ, n_tot = collect(db, actor)
            sr = (n_succ / n_tot) if n_tot else 0.0
            if args.schema == "human":
                w.writerow([fmt, n_tot, n_succ, f"{sr:.4f}"])
            else:
                w.writerow([args.site, args.run, fmt, n_tot, n_succ,
                            f"{sr:.4f}"])
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
