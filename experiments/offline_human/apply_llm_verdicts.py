from __future__ import annotations
import json, sqlite3, zipfile, re, html
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "itds/offline/trajectories/trajectories"
HUMAN_DIR = ROOT / "itds/offline_human"
TEST_RAW = ROOT / "third_party/webarena/test.raw.json"

VERDICT_FILES_LLM = [
    "verdicts_llm_judge.jsonl",
    "verdicts_llm_judge_rescore.jsonl",
    "verdicts_llm_judge_map_fuzzy.jsonl",
    "verdicts_llm_judge_pass_a.jsonl",
    "verdicts_llm_judge_pass_b_gpt4o.jsonl",
    "verdicts_llm_judge_debate.jsonl",
]
VERDICT_FILES_BOOL = [
    "verdicts_trace_eval.jsonl",
    "verdicts.jsonl",
]


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_SCRIPT_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.S | re.I)


def html_to_text(s: str, max_chars: int = 10000) -> str:
    if not s:
        return ""
    s = _SCRIPT_RE.sub(" ", s)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = _WS_RE.sub(" ", s).strip()
    return s[:max_chars]


def _read_trace(tid: int) -> str:
    p = TRACES / f"{tid}.trace.zip"
    if not p.exists():
        return ""
    try:
        with zipfile.ZipFile(p) as zf:
            for name in zf.namelist():
                if name.endswith(".trace"):
                    return zf.read(name).decode("utf-8", errors="replace")
    except Exception:
        return ""
    return ""


def build_snapshot_index(tid: int) -> dict[str, dict]:
    """Map callId -> {url, html_text}.  Stores the AFTER snapshot if present, else BEFORE."""
    blob = _read_trace(tid)
    if not blob:
        return {}
    by_call: dict[str, dict] = {}
    for line in blob.splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") != "frame-snapshot":
            continue
        snap = ev.get("snapshot") or {}
        if not snap.get("isMainFrame"):
            continue
        call_id = snap.get("callId") or ""
        snap_name = snap.get("snapshotName") or ""
        url = snap.get("frameUrl") or ""
        html_arr = snap.get("html") or []
        text_chunks: list[str] = []

        def _walk(node):
            if isinstance(node, str):
                text_chunks.append(node)
            elif isinstance(node, list):
                for child in node:
                    _walk(child)

        _walk(html_arr)
        body_text = html_to_text(" ".join(text_chunks))
        cur = by_call.get(call_id)
        is_after = snap_name.startswith("after@")
        if cur is None or (is_after and cur.get("_kind") != "after"):
            by_call[call_id] = {"url": url, "text": body_text,
                                 "_kind": "after" if is_after else "before"}
    return by_call



def load_jsonl(p: Path):
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def aggregate_verdicts() -> dict[int, dict]:
    """task_id -> {success: bool, sources: list[str]}"""
    succ: dict[int, list[str]] = defaultdict(list)
    fail_only: set[int] = set()
    for fname in VERDICT_FILES_LLM:
        for r in load_jsonl(HUMAN_DIR / fname):
            tid = r.get("task_id")
            v = r.get("verdict")
            if tid is None or not isinstance(v, str):
                continue
            if v.lower() == "success":
                succ[tid].append(fname)
            else:
                fail_only.add(tid)
    for fname in VERDICT_FILES_BOOL:
        for r in load_jsonl(HUMAN_DIR / fname):
            tid = r.get("task_id")
            if tid is None:
                continue
            if r.get("success"):
                succ[tid].append(fname)
            else:
                fail_only.add(tid)
    out: dict[int, dict] = {}
    seen = set(succ) | fail_only
    for tid in seen:
        if tid in succ:
            out[tid] = {"success": True, "sources": succ[tid]}
        else:
            out[tid] = {"success": False, "sources": []}
    return out



BUCKET_FOR_TYPE = {
    "gitlab": "gitlab",
    "shopping": "shopping",
    "shopping_admin": "shopping_admin",
    "reddit": "reddit",
    "map": "map",
}


def bucket_dir_for(task_type: str, sites: list[str]) -> str:
    if isinstance(sites, list) and len(sites) >= 2:
        # cross-site
        sl = sorted(sites)
        # Existing dirs:
        candidates = ["cross_site_gitlab_reddit", "cross_site_map_shopping_admin",
                      "cross_site_map_wikipedia", "cross_site_reddit_shopping"]
        for c in candidates:
            parts = c.removeprefix("cross_site_").split("_")
            # parts may include 2-word sites; rebuild possible orderings
            if set(sl) & set(parts) == set(sl):
                return c
    return BUCKET_FOR_TYPE.get(task_type, task_type)


def rewrite_observation(obs: dict | str, snap_idx: dict, fallback_url: str = "") -> str:
    if isinstance(obs, str):
        return obs 
    if not isinstance(obs, dict):
        return f"URL: {fallback_url}\n\nPage content:\n"
    url = obs.get("url") or fallback_url
    ref = obs.get("snapshot_ref") or ""
    call_id = ""
    if "callId=" in ref:
        call_id = ref.split("callId=", 1)[1]
    text = ""
    if call_id and call_id in snap_idx:
        text = snap_idx[call_id]["text"]
        if not url:
            url = snap_idx[call_id]["url"]
    return f"URL: {url}\n\nPage content:\n{text}"


def derive_action_types(epis: list[dict]) -> Counter:
    c: Counter = Counter()
    for step in epis:
        a = step.get("action") or {}
        if not a:
            continue
        args = a.get("args") or {}
        api = args.get("playwright_api") or a.get("name") or ""
        if "click" in api: c["click"] += 1
        elif "fill" in api or "type" in api or "press" in api: c["fill"] += 1
        elif "goto" in api: c["goto"] += 1
        elif "select" in api: c["select_option"] += 1
        elif "hover" in api: c["hover"] += 1
        elif api: c[api] += 1
    return c


def derive_unique_pages(epis: list[dict]) -> int:
    urls = set()
    for step in epis:
        obs = (step.get("input") or {}).get("observation")
        if isinstance(obs, dict) and obs.get("url"):
            urls.add(obs["url"])
        elif isinstance(obs, str):
            m = re.match(r"URL:\s*(\S+)", obs)
            if m: urls.add(m.group(1))
        u_after = ((step.get("obs") or {}).get("url_after"))
        if u_after: urls.add(u_after)
    return len(urls)


def main():
    test_raw = json.loads(TEST_RAW.read_text())
    tasks_meta = {t["task_id"]: t for t in test_raw}
    verdicts = aggregate_verdicts()

    n_succ = sum(1 for v in verdicts.values() if v["success"])
    print(f"Aggregated verdicts: {n_succ} successes / {len(verdicts)} judged tasks")

    snap_cache: dict[int, dict] = {}

    def snap_for(tid):
        if tid not in snap_cache:
            snap_cache[tid] = build_snapshot_index(tid)
        return snap_cache[tid]

    bucket_dbs = sorted(HUMAN_DIR.glob("*/*_human.db"))
    print(f"\nFound {len(bucket_dbs)} bucket DBs")

    total_updated = 0
    for db_path in bucket_dbs:
        db = sqlite3.connect(db_path)
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT id, agent_id, ctrl_ctx, epis_ctx, query_ctx, metadata, H, label FROM experiences"
        ).fetchall()
        for row in rows:
            tid = int(json.loads(row["query_ctx"])["task_id"].split(".")[1])
            meta = json.loads(row["metadata"])
            epis = json.loads(row["epis_ctx"])
            snap_idx = snap_for(tid)

            for step in epis:
                if not isinstance(step, dict): continue
                inp = step.get("input") or {}
                if "observation" in inp:
                    inp["observation"] = rewrite_observation(
                        inp["observation"], snap_idx,
                        fallback_url=meta.get("final_url", "")
                    )
                step["input"] = inp

            v = verdicts.get(tid, {"success": False, "sources": []})
            success = bool(v["success"])

            action_types = derive_action_types(epis)
            unique_pages = derive_unique_pages(epis)
            total_steps = meta.get("total_steps") or len(epis)
            max_steps = meta.get("max_steps") or 30
            new_meta = dict(meta)
            new_meta.update({
                "success": success,
                "score": 1.0 if success else 0.0,
                "state_gain": 1.0 if success else 0.0,
                "total_steps": total_steps,
                "max_steps": max_steps,
                "unique_pages": unique_pages,
                "action_types": dict(action_types),
                "progress": 1.0 if success else 0.0,
                "subgoals_hit": [],
                "subgoals_total": 0,
                "model": "human",
                "injected_experiences": [],
                "env_crash": False,
                "eval_status": "llm_judged",
                "llm_judge_verdict_sources": v["sources"],
            })
            new_meta.pop("eval_pending", None)

            label = "good" if success else "bad"

            db.execute(
                "UPDATE experiences SET epis_ctx=?, metadata=?, label=? WHERE id=?",
                (json.dumps(epis), json.dumps(new_meta), label, row["id"]),
            )
            total_updated += 1
        db.commit()
        db.close()
    print(f"Updated {total_updated} rows across {len(bucket_dbs)} DBs")

    print("\n=== FINAL TALLY ===")
    grand_total = 0; grand_succ = 0
    for db_path in sorted(HUMAN_DIR.glob("*/*_human.db")):
        db = sqlite3.connect(db_path)
        n = db.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]
        s = db.execute("SELECT COUNT(*) FROM experiences WHERE label='good'").fetchone()[0]
        print(f"  {db_path.parent.name}: {s}/{n} success")
        grand_total += n; grand_succ += s
        db.close()
    pct = 100 * grand_succ / grand_total if grand_total else 0
    print(f"\nTotal: {grand_succ}/{grand_total} = {pct:.2f}%")


if __name__ == "__main__":
    main()
