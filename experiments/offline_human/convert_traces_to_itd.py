"""Convert WebArena human Playwright traces -> 1 Trace row per trace.

Source : two release zips under ``itds/offline/trajectories-*.zip`` containing
         ``trajectories/<task_id>.trace.zip`` (Playwright trace archives).
Target : ``itds/offline_human/<bucket>/<bucket>_human.db`` (sqlite, same
         ``experiences`` schema as the rest of the project).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sqlite3
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RELEASE_ZIPS = [
    REPO_ROOT / "itds/offline/trajectories-20260506T124738Z-3-001.zip",
    REPO_ROOT / "itds/offline/trajectories-20260506T124738Z-3-002.zip",
]
DEFAULT_OUT_DIR = REPO_ROOT / "itds/offline_human"
DEFAULT_TEST_RAW = Path(__file__).resolve().parents[2] / "third_party/webarena/test.raw.json"
TRACE_NAME_RE = re.compile(r"trajectories/(\d+)\.trace\.zip$")

EXPERIENCES_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id TEXT NOT NULL,
    ctrl_ctx TEXT NOT NULL,
    epis_ctx TEXT NOT NULL,
    query_ctx TEXT NOT NULL,
    metadata TEXT,
    H INTEGER NOT NULL,
    label TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_agent_id ON experiences(agent_id);
CREATE INDEX IF NOT EXISTS idx_timestamp ON experiences(timestamp DESC);
"""


def site_bucket(task: dict) -> str:
    sites = task.get("sites") or []
    if not sites:
        return "unknown"
    if len(sites) == 1:
        return sites[0]
    return "cross_site_" + "_".join(sorted(sites))


def load_tasks(path: Path) -> dict[int, dict]:
    tasks = json.loads(path.read_text())
    return {int(t["task_id"]): t for t in tasks}


def parse_trace_events(raw: bytes) -> list[dict]:
    """Parse a Playwright ``trace.trace`` (JSONL) blob."""
    events: list[dict] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            # Trace files are normally clean JSONL; skip stragglers silently.
            continue
    return events


def extract_actions(events: list[dict]) -> list[dict]:
    """Reduce trace events to one record per user-action API call.

    Joins the ``before`` / ``input`` / ``after`` triples sharing a ``callId``
    plus the most recent ``Frame.navigated`` URL preceding/following them.
    """
    by_id: dict[str, dict] = defaultdict(dict)
    order: list[str] = []
    nav_history: list[tuple[float, str]] = []

    for ev in events:
        et = ev.get("type")
        if et == "event" and ev.get("class") == "Frame" and ev.get("method") == "navigated":
            url = ev.get("params", {}).get("url")
            if url:
                nav_history.append((ev.get("time", 0.0) or 0.0, url))
            continue
        cid = ev.get("callId")
        if not cid:
            continue
        if cid not in by_id:
            order.append(cid)
        if et == "before":
            by_id[cid]["before"] = ev
        elif et == "input":
            by_id[cid]["input"] = ev
        elif et == "after":
            by_id[cid]["after"] = ev

    actions: list[dict] = []
    for cid in order:
        triple = by_id[cid]
        before = triple.get("before") or {}
        api = before.get("apiName") or f"{before.get('class','?')}.{before.get('method','?')}"
        # Filter to user-driven page interactions; drop internal context calls.
        if not api.startswith(("frame.", "page.", "elementHandle.", "locator.", "keyboard.")):
            continue
        start = before.get("startTime") or 0.0
        url_before = next((u for t, u in reversed(nav_history) if t <= start), None)
        end = (triple.get("after") or {}).get("endTime") or start
        url_after = next((u for t, u in reversed(nav_history) if t <= end), url_before)
        params = before.get("params") or {}
        ipt = triple.get("input") or {}
        actions.append(
            {
                "call_id": cid,
                "api": api,
                "selector": params.get("selector"),
                "params": params,
                "point": ipt.get("point"),
                "url_before": url_before,
                "url_after": url_after,
                "start_time": start,
                "end_time": end,
            }
        )
    return actions


def render_action_text(act: dict) -> str:
    """Render one Playwright action as a single readable call string."""
    api = act["api"]
    sel = act.get("selector")
    params = dict(act.get("params") or {})
    params.pop("selector", None)
    bits: list[str] = []
    if sel is not None:
        bits.append(json.dumps(sel))
    for k, v in params.items():
        try:
            bits.append(f"{k}={json.dumps(v)}")
        except TypeError:
            bits.append(f"{k}={v!r}")
    return f"{api}({', '.join(bits)})"


def build_episodic_steps(actions: list[dict], task_id: int) -> list[dict]:
    """Build the ``epis_ctx`` list of per-step dicts mirroring Trace+Step layout."""
    steps: list[dict] = []
    last_idx = len(actions) - 1
    for i, act in enumerate(actions):
        steps.append(
            {
                "role": "agent",
                "input": {
                    "observation": {
                        "url": act["url_before"],
                        "snapshot_ref": (
                            f"trajectories/{task_id}.trace.zip"
                            f"#callId={act['call_id']}"
                        ),
                    },
                    "step_index": i,
                },
                "action": {
                    "type": "text",
                    "name": "act",
                    "args": {
                        "thought": "",
                        "text": render_action_text(act),
                        "playwright_api": act["api"],
                        "selector": act.get("selector"),
                        "params": act.get("params") or {},
                        "point": act.get("point"),
                    },
                },
                "obs": {
                    "reward": 0,
                    "done": i == last_idx,
                    "won": False,
                    "url_after": act["url_after"],
                },
                "links": [],
            }
        )
    return steps


def build_row(task: dict, actions: list[dict], trace_archive: str) -> dict:
    task_id = int(task["task_id"])
    template_id = task.get("intent_template_id")
    intent = task.get("intent")
    intent_template = task.get("intent_template")
    sites = task.get("sites") or []
    bucket = site_bucket(task)

    epis_steps = build_episodic_steps(actions, task_id)
    final_url = epis_steps[-1]["obs"]["url_after"] if epis_steps else None

    ctrl_ctx = {
        "C_know": "webarena",
        "C_guard": "complete the task using available actions",
        "H_max": max(30, len(epis_steps)),
        "task_description": intent,
    }
    query_ctx = {
        "task_id": f"webarena.{task_id}",
        "task_type": bucket,
        "split": "all",
    }
    metadata = {
        "task_id": task_id,
        "task_type": bucket,
        "benchmark": "webarena",
        "source": "webarena_human_demo",
        "model": "human",
        "template_id": int(template_id) if template_id is not None else None,
        "intent_template": intent_template,
        "instantiation_dict": task.get("instantiation_dict") or {},
        "sites": sites,
        "total_steps": len(epis_steps),
        "max_steps": ctrl_ctx["H_max"],
        "action_format": "playwright_selector",
        "trace_archive": trace_archive,
        "final_url": final_url,
        "success": None,
        "score": None,
        "eval_pending": True,
        "synthetic": False,
    }
    agent_id = f"webarena-human-{bucket}-0"
    label = "human_demo"
    return {
        "agent_id": agent_id,
        "ctrl_ctx": json.dumps(ctrl_ctx, ensure_ascii=False),
        "epis_ctx": json.dumps(epis_steps, ensure_ascii=False),
        "query_ctx": json.dumps(query_ctx, ensure_ascii=False),
        "metadata": json.dumps(metadata, ensure_ascii=False),
        "H": len(epis_steps),
        "label": label,
        "_bucket": bucket,
        "_task_id": task_id,
    }


def open_db(out_dir: Path, bucket: str) -> sqlite3.Connection:
    bucket_dir = out_dir / bucket
    bucket_dir.mkdir(parents=True, exist_ok=True)
    db_path = bucket_dir / f"{bucket}_human.db"
    con = sqlite3.connect(db_path)
    con.executescript(EXPERIENCES_SCHEMA)
    return con


def upsert_row(con: sqlite3.Connection, row: dict) -> None:
    # Idempotency: delete any prior row for the same task_id under this agent.
    con.execute(
        "DELETE FROM experiences WHERE agent_id = ? AND json_extract(metadata,'$.task_id') = ?",
        (row["agent_id"], row["_task_id"]),
    )
    con.execute(
        "INSERT INTO experiences (agent_id, ctrl_ctx, epis_ctx, query_ctx, metadata, H, label) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            row["agent_id"],
            row["ctrl_ctx"],
            row["epis_ctx"],
            row["query_ctx"],
            row["metadata"],
            row["H"],
            row["label"],
        ),
    )


def iterate_traces(zip_paths: list[Path]):
    """Yield ``(task_id, trace_bytes, archive_basename)`` for every inner trace."""
    for zp in zip_paths:
        if not zp.exists():
            print(f"[skip] missing release zip: {zp}", file=sys.stderr)
            continue
        with zipfile.ZipFile(zp) as outer:
            for name in outer.namelist():
                m = TRACE_NAME_RE.match(name)
                if not m:
                    continue
                task_id = int(m.group(1))
                with outer.open(name) as inner_fp:
                    inner_blob = inner_fp.read()
                with zipfile.ZipFile(io.BytesIO(inner_blob)) as inner_zip:
                    if "trace.trace" not in inner_zip.namelist():
                        print(f"[skip] no trace.trace in {name}", file=sys.stderr)
                        continue
                    trace_bytes = inner_zip.read("trace.trace")
                yield task_id, trace_bytes, f"{zp.name}::{name}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-zip", action="append", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--test-raw", type=Path, default=DEFAULT_TEST_RAW)
    ap.add_argument("--limit", type=int, default=None, help="Stop after N traces (debug).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    zips = args.release_zip or DEFAULT_RELEASE_ZIPS
    tasks = load_tasks(args.test_raw)

    counts_per_bucket: dict[str, int] = defaultdict(int)
    skipped_no_task: list[int] = []
    skipped_no_actions: list[int] = []
    open_dbs: dict[str, sqlite3.Connection] = {}
    n_total = 0

    try:
        for task_id, trace_bytes, archive in iterate_traces(zips):
            if args.limit is not None and n_total >= args.limit:
                break
            n_total += 1
            task = tasks.get(task_id)
            if task is None:
                skipped_no_task.append(task_id)
                continue
            events = parse_trace_events(trace_bytes)
            actions = extract_actions(events)
            if not actions:
                skipped_no_actions.append(task_id)
                continue
            row = build_row(task, actions, archive)
            bucket = row["_bucket"]
            if not args.dry_run:
                if bucket not in open_dbs:
                    open_dbs[bucket] = open_db(args.out_dir, bucket)
                upsert_row(open_dbs[bucket], row)
            counts_per_bucket[bucket] += 1
        for con in open_dbs.values():
            con.commit()
    finally:
        for con in open_dbs.values():
            con.close()

    print(f"\nProcessed {n_total} trace files")
    print(f"  written rows: {sum(counts_per_bucket.values())}")
    print(f"  skipped (task_id not in test.raw.json): {len(skipped_no_task)} {skipped_no_task[:10]}")
    print(f"  skipped (no actions in trace):          {len(skipped_no_actions)} {skipped_no_actions[:10]}")
    print("  per-bucket rows:")
    for b in sorted(counts_per_bucket):
        print(f"    {b:35s} {counts_per_bucket[b]:4d}")
    if not args.dry_run:
        print(f"  out dir: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
