from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CATEG = REPO / "results/offline/subgoals/categorization_3way.json"
DEFAULT_SRC_ROOT = REPO / "itds/offline_human"
DEFAULT_OUT_ROOT = REPO / "itds/offline_human/categorized"

CATEGORIES = ("good", "almost_good", "bad")


def load_categorization(path: Path) -> dict[int, str]:
    data = json.loads(path.read_text())
    tid_to_cat: dict[int, str] = {}
    for cat in CATEGORIES:
        for entry in data.get(cat, []):
            tid_to_cat[int(entry["task_id"])] = cat
    return tid_to_cat


def init_dest_db(src_db: Path, dst_db: Path) -> None:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    if dst_db.exists():
        dst_db.unlink()
    # Copy schema only by attaching and selecting CREATE statements.
    src = sqlite3.connect(src_db)
    schema_sql = [
        row[0]
        for row in src.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND type IN ('table','index') "
            "AND name NOT LIKE 'sqlite_%'"
        )
    ]
    src.close()
    dst = sqlite3.connect(dst_db)
    for stmt in schema_sql:
        dst.execute(stmt)
    dst.commit()
    dst.close()


def copy_rows(src_db: Path, dst_db: Path, rows: list[sqlite3.Row], new_label: str) -> int:
    if not rows:
        return 0
    dst = sqlite3.connect(dst_db)
    cols = rows[0].keys()
    label_idx = cols.index("label")
    placeholders = ",".join("?" for _ in cols)
    col_list = ",".join(cols)
    payload = []
    for r in rows:
        vals = list(r)
        vals[label_idx] = new_label
        payload.append(vals)
    dst.executemany(f"INSERT INTO experiences ({col_list}) VALUES ({placeholders})", payload)
    dst.commit()
    dst.close()
    return len(payload)


def process_site(src_db: Path, out_root: Path, tid_to_cat: dict[int, str]) -> dict[str, int]:
    site_dir = src_db.parent.name
    out_dir = out_root / site_dir
    src = sqlite3.connect(src_db)
    src.row_factory = sqlite3.Row

    buckets: dict[str, list[sqlite3.Row]] = defaultdict(list)
    unknown: list[int] = []
    for row in src.execute("SELECT * FROM experiences"):
        meta = json.loads(row["metadata"]) if row["metadata"] else {}
        tid = meta.get("task_id")
        cat = tid_to_cat.get(int(tid)) if tid is not None else None
        if cat is None:
            unknown.append(tid)
            continue
        buckets[cat].append(row)
    src.close()

    counts = {c: 0 for c in CATEGORIES}
    for cat in CATEGORIES:
        dst_db = out_dir / f"{cat}.db"
        init_dest_db(src_db, dst_db)
        counts[cat] = copy_rows(src_db, dst_db, buckets.get(cat, []), cat)
    if unknown:
        counts["_unknown"] = len(unknown)
        counts["_unknown_tids"] = unknown  # type: ignore[assignment]
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categorization", type=Path, default=DEFAULT_CATEG)
    ap.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--clean", action="store_true", help="Wipe out-root before writing")
    args = ap.parse_args()

    tid_to_cat = load_categorization(args.categorization)
    print(f"Loaded {len(tid_to_cat)} categorized tasks from {args.categorization}")

    if args.clean and args.out_root.exists():
        shutil.rmtree(args.out_root)

    src_dbs = sorted(p for p in args.src_root.glob("*/*.db") if args.out_root not in p.parents)
    summary: dict[str, dict[str, int]] = {}
    for src_db in src_dbs:
        counts = process_site(src_db, args.out_root, tid_to_cat)
        site_dir = src_db.parent.name
        summary[site_dir] = counts
        line = " ".join(f"{c}={counts[c]}" for c in CATEGORIES)
        extra = ""
        if "_unknown" in counts:
            extra = f"  unknown={counts['_unknown']} (tids={counts['_unknown_tids']})"
        print(f"  {site_dir:<32} {line}{extra}")

    totals = Counter()
    for s, c in summary.items():
        for k in CATEGORIES:
            totals[k] += c[k]
    print(f"\nTOTALS: " + " ".join(f"{k}={totals[k]}" for k in CATEGORIES))

    manifest = args.out_root / "manifest.json"
    manifest.write_text(json.dumps({"per_site": summary, "totals": dict(totals)}, indent=2))
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()
