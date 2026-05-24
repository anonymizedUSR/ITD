from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FORMATS = ["examples", "rules", "reflections", "all"]
FORMAT_LABELS = {
    "examples":    "Examples",
    "rules":       "Rules",
    "reflections": "Reflections",
    "all":         "Combined",
}


def read_human(path: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["format"]] = (int(r["n_success"]), int(r["n_tasks"]))
    return out


def read_agent(path: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["format"]] = (int(r["successes"]), int(r["tasks"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=str(REPO_ROOT / "results" /
                                           "offline_human_map_success.csv"))
    ap.add_argument("--agent", default=str(REPO_ROOT / "results" /
                                           "offline_agent_map_success.csv"))
    ap.add_argument("--out",   default=str(REPO_ROOT / "results" /
                                           "rq3_cross_agent_map.csv"))
    args = ap.parse_args()

    human = read_human(Path(args.human))
    agent = read_agent(Path(args.agent))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "reuse_format",
            "human_successes", "human_tasks", "human_sr_pct",
            "agent_successes", "agent_tasks", "agent_sr_pct",
            "delta_pct",
        ])
        for fmt in FORMATS:
            hs, ht = human.get(fmt, (0, 0))
            as_, at = agent.get(fmt, (0, 0))
            h_sr = (hs / ht * 100.0) if ht else 0.0
            a_sr = (as_ / at * 100.0) if at else 0.0
            w.writerow([
                FORMAT_LABELS[fmt],
                hs, ht, f"{h_sr:.1f}",
                as_, at, f"{a_sr:.1f}",
                f"{a_sr - h_sr:+.1f}",
            ])
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
