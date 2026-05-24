from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import sqlite3
import sys
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from html import escape as html_escape
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HUMAN_DIR = REPO_ROOT / "itds/offline_human"
DEFAULT_AUTH_DIR = REPO_ROOT / ".auth"
# Auth-state files we have on disk; missing ones fall back to the
# combined gitlab.shopping.shopping_admin.reddit_state.json.
COMBINED_AUTH = "gitlab.shopping.shopping_admin.reddit_state.json"

# Make sure the OpenRouter shim for `gpt-4-1106-preview` -> a real model is
# applied before we ever import webarena.evaluation_harness — this is what
# makes fuzzy_match / ua_match work without a real OpenAI key.
sys.path.insert(0, str(REPO_ROOT))
try:
    from src.benchmarks.webarena_env import _patch_webarena_evaluator_model  # noqa: E402
    _patch_webarena_evaluator_model()
except Exception:  # noqa: BLE001
    pass
DEFAULT_RELEASE_ZIPS = [
    REPO_ROOT / "itds/offline/trajectories-20260506T124738Z-3-001.zip",
    REPO_ROOT / "itds/offline/trajectories-20260506T124738Z-3-002.zip",
]
DEFAULT_TEST_RAW = Path(__file__).resolve().parents[2] / "third_party/webarena/test.raw.json"
TRACE_NAME_RE = re.compile(r"trajectories/(\d+)\.trace\.zip$")

# WebArena URL placeholders -> env var name -> hard-coded fallback for offline.
URL_PLACEHOLDERS = {
    "__SHOPPING__": ("SHOPPING", "http://localhost:7770"),
    "__SHOPPING_ADMIN__": ("SHOPPING_ADMIN", "http://localhost:7780/admin"),
    "__REDDIT__": ("REDDIT", "http://localhost:9999"),
    "__GITLAB__": ("GITLAB", "http://localhost:8023"),
    "__MAP__": ("MAP", "http://localhost:3000"),
    "__WIKIPEDIA__": ("WIKIPEDIA", "http://localhost:8888/wikipedia_en_all_maxi_2022-05"),
    "__HOMEPAGE__": ("HOMEPAGE", "http://localhost:4399"),
}

# Void HTML elements (no closing tag, no children) per WHATWG.
VOID_ELEMENTS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input",
     "link", "meta", "param", "source", "track", "wbr"}
)

logger = logging.getLogger("eval_trace_final_state")


# --------------------------------------------------------------------------- #
# Trace extraction
# --------------------------------------------------------------------------- #

def open_trace(release_zips: list[Path], task_id: int) -> bytes | None:
    """Return the raw ``trace.trace`` bytes for one task, or ``None``."""
    for zp in release_zips:
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as outer:
            inner_name = f"trajectories/{task_id}.trace.zip"
            if inner_name not in outer.namelist():
                continue
            inner_blob = outer.read(inner_name)
        with zipfile.ZipFile(io.BytesIO(inner_blob)) as inner:
            if "trace.trace" in inner.namelist():
                return inner.read("trace.trace")
    return None


def parse_events(blob: bytes) -> list[dict]:
    out = []
    for line in blob.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def extract_final_state(events: list[dict]) -> dict:
    """Pull the last navigation URL and the last frame-snapshot."""
    final_url = None
    last_snap = None
    typed_texts: list[str] = []

    for ev in events:
        et = ev.get("type")
        if et == "event" and ev.get("class") == "Frame" and ev.get("method") == "navigated":
            url = ev.get("params", {}).get("url")
            if url:
                final_url = url
        elif et == "frame-snapshot":
            snap = ev.get("snapshot") or {}
            if snap.get("isMainFrame"):
                last_snap = snap
                final_url = snap.get("frameUrl") or final_url
        elif et == "before":
            api = ev.get("apiName", "")
            params = ev.get("params") or {}
            if api in ("frame.fill", "page.fill", "locator.fill"):
                v = params.get("value")
                if isinstance(v, str) and v.strip():
                    typed_texts.append(v)
            elif api in ("frame.type", "page.type", "locator.type",
                         "keyboard.type"):
                v = params.get("text")
                if isinstance(v, str) and v.strip():
                    typed_texts.append(v)

    return {
        "final_url": final_url,
        "snapshot": last_snap,
        "typed_texts": typed_texts,
    }


# --------------------------------------------------------------------------- #
# Snapshot tree -> HTML reconstruction
# --------------------------------------------------------------------------- #

def _serialize_node(node) -> str:
    """Convert one Playwright snapshot node (list/str/int) to HTML."""
    if isinstance(node, str):
        return html_escape(node, quote=False)
    if isinstance(node, (int, float)):
        return html_escape(str(node), quote=False)
    if not isinstance(node, list) or not node:
        return ""

    tag = node[0]
    if not isinstance(tag, str):
        return ""
    tag_lower = tag.lower()

    attrs: dict = {}
    children_start = 1
    if len(node) > 1 and isinstance(node[1], dict):
        attrs = node[1]
        children_start = 2

    attr_str = ""
    for k, v in attrs.items():
        if v is None:
            attr_str += f' {k}'
        else:
            attr_str += f' {k}="{html_escape(str(v), quote=True)}"'

    if tag_lower in VOID_ELEMENTS:
        return f"<{tag_lower}{attr_str}/>"

    inner = "".join(_serialize_node(c) for c in node[children_start:])
    return f"<{tag_lower}{attr_str}>{inner}</{tag_lower}>"


def snapshot_to_html(snap: dict) -> str:
    """Reconstruct full HTML doc from a Playwright frame-snapshot."""
    if not snap:
        return ""
    doctype = snap.get("doctype") or "html"
    body = _serialize_node(snap.get("html") or [])
    return f"<!DOCTYPE {doctype}>{body}"


def site_urls() -> dict[str, str]:
    out = {}
    for placeholder, (envvar, fallback) in URL_PLACEHOLDERS.items():
        out[placeholder] = os.environ.get(envvar) or fallback
    return out


def ensure_webarena_env_vars() -> None:
    """``webarena.evaluation_harness.__init__`` asserts that SHOPPING /
    REDDIT / GITLAB / ... env vars are set, otherwise it raises at import.
    Populate them with localhost defaults if the parent shell didn't already.
    """
    for placeholder, (envvar, fallback) in URL_PLACEHOLDERS.items():
        if not os.environ.get(envvar):
            os.environ[envvar] = fallback


def substitute_placeholders(text: str, urls: dict[str, str]) -> str:
    if not isinstance(text, str):
        return text
    for ph, val in urls.items():
        text = text.replace(ph, val)
    return text


def build_config(task: dict, urls: dict[str, str]) -> dict:
    """Build a WebArena evaluator config dict for one task (in-memory).

    Mirrors what ``webarena/config_files/<task_id>.json`` contains, including
    placeholder substitution.
    """
    eval_block = json.loads(json.dumps(task.get("eval", {})))
    if eval_block.get("reference_url"):
        eval_block["reference_url"] = substitute_placeholders(
            eval_block["reference_url"], urls
        )
    for tgt in eval_block.get("program_html") or []:
        if tgt.get("url"):
            tgt["url"] = substitute_placeholders(tgt["url"], urls)
    return {
        "task_id": task["task_id"],
        "intent": task.get("intent", ""),
        "intent_template": task.get("intent_template", ""),
        "sites": task.get("sites", []),
        "eval": eval_block,
        # WebArena evaluators only read ``intent`` and ``eval``; the rest is
        # filler to satisfy any defensive code paths.
        "start_url": "",
        "geolocation": None,
        "require_reset": False,
        "storage_state": None,
        "require_login": False,
    }


def normalize_for_url_match(url: str) -> str:
    """Normalize URL host so trace's recording-time host matches local one.

    Replaces ANY non-localhost host with ``localhost`` (port preserved) so we
    can compare a trace recorded on a remote box (e.g. EC2, metis.lti.cs.cmu,
    miniserver1875.asuscomm) against a localhost-substituted reference URL.
    Strips trailing slash. Lowercases scheme.
    """
    if not isinstance(url, str):
        return url
    url = url.strip()
    url = re.sub(
        r"(https?://)([^/:]+)(:\d+)?",
        lambda m: m.group(1) + "localhost" + (m.group(3) or ""),
        url,
        count=1,
    )
    return url.rstrip("/")


def resolve_storage_state(task: dict, auth_dir: Path) -> Path | None:
    """Map a task's ``storage_state`` field to a file we have on disk.

    Falls back to the combined auth file when the per-site combo isn't
    individually packaged (e.g. ``gitlab.reddit_state.json``).
    """
    ss = task.get("storage_state")
    if not ss:
        return None
    name = Path(ss).name
    p = auth_dir / name
    if p.exists():
        return p
    combined = auth_dir / COMBINED_AUTH
    if combined.exists():
        return combined
    return None


def run_webarena_eval(eval_types: list[str], config_eval: dict, intent: str,
                      final_url: str | None, answer: str | None,
                      storage_state: Path | None, browser_pw,
                      ) -> tuple[dict[str, dict], str | None]:
    """Run WebArena's real evaluators against the trace's final state.

    A single Playwright page is navigated to ``final_url`` (with the task's
    auth state if available). We then call each evaluator in ``eval_types``
    individually \u2014 same code path as ``evaluator_router``, just per-type so
    we can record per-evaluator scores and reasons.

    The synthesized trajectory is ``[create_stop_action(answer or "")]`` so
    ``StringEvaluator`` (which reads ``trajectory[-1]["answer"]``) sees the
    LLM-extracted / typed answer text. ``URLEvaluator`` and
    ``HTMLContentEvaluator`` ignore the trajectory and read ``page.url`` /
    ``page`` directly.

    Returns ``(per_evaluator, nav_error)``. ``nav_error`` is a short string
    when the initial navigation failed (so the caller can annotate
    skip_reasons), else ``None``.
    """
    import tempfile

    from webarena.browser_env.actions import create_stop_action
    from webarena.evaluation_harness.evaluators import (
        HTMLContentEvaluator,
        StringEvaluator,
        URLEvaluator,
    )

    cls_map = {
        "url_match": URLEvaluator,
        "string_match": StringEvaluator,
        "program_html": HTMLContentEvaluator,
    }
    per_eval: dict[str, dict] = {}

    # Build a full config file (eval block + intent) for the evaluators.
    full_cfg = {"eval": config_eval, "intent": intent or ""}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
        json.dump(full_cfg, tmp)
        tmp_path = tmp.name

    trajectory = [create_stop_action(answer or "")]
    nav_error: str | None = None

    ctx_kwargs: dict = {}
    if storage_state is not None:
        ctx_kwargs["storage_state"] = str(storage_state)
    ctx = browser_pw.new_context(**ctx_kwargs)
    page = ctx.new_page()
    try:
        nav_url = normalize_for_url_match(final_url) if final_url else None
        if nav_url and nav_url.startswith(("http://", "https://")):
            try:
                page.goto(nav_url, wait_until="domcontentloaded",
                          timeout=30_000)
                try:
                    page.wait_for_load_state("networkidle", timeout=5_000)
                except Exception:  # noqa: BLE001
                    pass
            except Exception as e:  # noqa: BLE001
                nav_error = f"goto_failed:{type(e).__name__}"
        elif "url_match" in eval_types or "program_html" in eval_types:
            nav_error = "no_final_url"

        for et in eval_types:
            cls = cls_map.get(et)
            if cls is None:
                per_eval[et] = {"score": 0.0,
                                "reason": f"unsupported_eval_type:{et}"}
                continue
            try:
                s = float(cls()(trajectory, tmp_path, page, None))
                per_eval[et] = {"score": s, "reason": "scored"}
            except Exception as e:  # noqa: BLE001
                per_eval[et] = {
                    "score": 0.0,
                    "reason": f"error:{type(e).__name__}:{str(e).splitlines()[0][:160]}",
                }
    finally:
        try:
            ctx.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return per_eval, nav_error


def fetch_visible_text_via_nav(final_url: str, storage_state: Path | None,
                               browser_pw) -> str:
    """Navigate to ``final_url`` on the live stack and return its visible text.

    Used by the LLM answer-extractor when the captured snapshot is too sparse
    or stale. Returns ``""`` on failure.
    """
    nav_url = normalize_for_url_match(final_url)
    if not nav_url.startswith(("http://", "https://")):
        return ""
    ctx_kwargs: dict = {}
    if storage_state is not None:
        ctx_kwargs["storage_state"] = str(storage_state)
    ctx = browser_pw.new_context(**ctx_kwargs)
    page = ctx.new_page()
    try:
        try:
            page.goto(nav_url, wait_until="domcontentloaded", timeout=30_000)
        except Exception:  # noqa: BLE001
            return ""
        try:
            page.wait_for_load_state("networkidle", timeout=5_000)
        except Exception:  # noqa: BLE001
            pass
        try:
            return page.content()
        except Exception:  # noqa: BLE001
            return ""
    finally:
        try:
            ctx.close()
        except Exception:  # noqa: BLE001
            pass


def evaluate_one(task: dict, trace_blob: bytes, urls: dict[str, str],
                 browser_pw, auth_dir: Path,
                 llm_client=None) -> dict:
    out: dict[str, Any] = {
        "task_id": int(task["task_id"]),
        "final_url": None,
        "has_snapshot": False,
        "n_typed_texts": 0,
        "answer_used": None,
        "per_evaluator": {},
        "skip_reasons": [],
        "score": None,
        "success": None,
        "eval_status": "unknown",
        "wall_time_s": 0.0,
    }
    t0 = time.time()
    try:
        events = parse_events(trace_blob)
        state = extract_final_state(events)
        out["final_url"] = state["final_url"]
        out["has_snapshot"] = state["snapshot"] is not None
        out["n_typed_texts"] = len(state["typed_texts"])
        snapshot_html = snapshot_to_html(state["snapshot"]) if state["snapshot"] else ""

        config_eval = build_config(task, urls)["eval"]
        storage_state = resolve_storage_state(task, auth_dir)
        out["storage_state"] = str(storage_state) if storage_state else None
        eval_types = config_eval.get("eval_types") or []
        if not eval_types:
            out["eval_status"] = "no_eval_types"
            return out

        scores: list[float] = []
        ans: str | None = None
        source: str | None = None
        if "string_match" in eval_types:
            ans = (max(state["typed_texts"], key=len)
                   if state["typed_texts"] else None)
            source = "typed_text" if ans else None
            if not ans and llm_client is not None:
                try:
                    from llm_extract_answer import extract_answer, html_to_visible_text  # type: ignore
                except ImportError:
                    from experiments.offline_human.llm_extract_answer import extract_answer, html_to_visible_text  # type: ignore
                page_html = ""
                if state["final_url"]:
                    page_html = fetch_visible_text_via_nav(
                        state["final_url"], storage_state, browser_pw,
                    )
                if (not page_html
                        or len(html_to_visible_text(page_html)) < 200) \
                        and snapshot_html:
                    page_html = snapshot_html
                if page_html and len(html_to_visible_text(page_html)) >= 20:
                    ans = extract_answer(
                        task.get("intent", ""),
                        state["final_url"] or "",
                        page_html,
                        llm_client,
                    )
                    if ans:
                        source = "llm_extract"
        out["answer_used"] = ans
        out["answer_source"] = source

        per_eval, nav_error = run_webarena_eval(
            eval_types=eval_types,
            config_eval=config_eval,
            intent=task.get("intent", ""),
            final_url=state["final_url"],
            answer=ans,
            storage_state=storage_state,
            browser_pw=browser_pw,
        )
        if nav_error:
            out["skip_reasons"].append(f"nav:{nav_error}")
        for et, info in per_eval.items():
            out["per_evaluator"][et] = info
            if info["reason"] != "scored":
                out["skip_reasons"].append(f"{et}:{info['reason']}")
            scores.append(info["score"])
        if "string_match" in eval_types and not ans:
            out["skip_reasons"].append("string_match:no_answer_in_trace")

        if any(r != "scored" for r in (e["reason"] for e in out["per_evaluator"].values())):
            out["eval_status"] = "partial"
        else:
            out["eval_status"] = "scored"
        prod = 1.0
        for s in scores:
            prod *= s
        out["score"] = prod
        out["success"] = bool(prod >= 1.0) if out["eval_status"] == "scored" else None
    except Exception as e: 
        out["eval_status"] = "fatal"
        out["skip_reasons"].append(
            f"fatal:{type(e).__name__}:{str(e).splitlines()[0][:200]}"
        )
        logger.warning("Fatal on task %s: %s\n%s", task.get("task_id"), e,
                       traceback.format_exc(limit=3))
    finally:
        out["wall_time_s"] = round(time.time() - t0, 3)
    return out



def load_tasks(path: Path) -> dict[int, dict]:
    tasks = json.loads(path.read_text())
    return {int(t["task_id"]): t for t in tasks}


def patch_metadata(db_path: Path, db_id: int, verdict: dict) -> None:
    con = sqlite3.connect(db_path)
    cur = con.execute("SELECT metadata FROM experiences WHERE id=?", (db_id,))
    (meta_str,) = cur.fetchone()
    meta = json.loads(meta_str)
    meta["success_trace_eval"] = verdict["success"]
    meta["score_trace_eval"] = verdict["score"]
    meta["eval_status_trace"] = verdict["eval_status"]
    meta["trace_eval_per_evaluator"] = verdict["per_evaluator"]
    meta["trace_eval_skip_reasons"] = verdict["skip_reasons"]
    meta["trace_eval_wall_time_s"] = verdict["wall_time_s"]
    con.execute(
        "UPDATE experiences SET metadata=? WHERE id=?",
        (json.dumps(meta, ensure_ascii=False), db_id),
    )
    con.commit()
    con.close()


def iter_rows(db_path: Path, task_id: int | None):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    sql = "SELECT id, metadata FROM experiences"
    args: list = []
    if task_id is not None:
        sql += " WHERE json_extract(metadata,'$.task_id') = ?"
        args.append(task_id)
    out = []
    for r in con.execute(sql, args):
        meta = json.loads(r["metadata"])
        out.append(
            {
                "_db_id": r["id"],
                "_task_id": int(meta.get("task_id")),
            }
        )
    con.close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--human-dir", type=Path, default=DEFAULT_HUMAN_DIR)
    ap.add_argument("--release-zip", action="append", type=Path, default=None)
    ap.add_argument("--test-raw", type=Path, default=DEFAULT_TEST_RAW)
    ap.add_argument("--bucket", action="append", default=None)
    ap.add_argument("--task-id", type=int, default=None)
    ap.add_argument("--task-ids", default=None,
                    help="Comma-separated list of task_ids to evaluate "
                         "(overrides --task-id and --bucket filters).")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verdicts-out", type=Path,
                    default=REPO_ROOT / "itds/offline_human/verdicts_trace_eval.jsonl")
    ap.add_argument("--no-patch", action="store_true",
                    help="Compute and print but do not modify DBs.")
    ap.add_argument("--auth-dir", type=Path, default=DEFAULT_AUTH_DIR,
                    help="Directory with WebArena *_state.json auth files.")
    ap.add_argument("--llm-extract", action="store_true",
                    help="For string_match tasks where the trace has no typed "
                         "answer, ask an LLM to read the final page and guess.")
    ap.add_argument("--llm-model", default="openai/gpt-4o-mini",
                    help="OpenRouter model id for --llm-extract.")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    ensure_webarena_env_vars()
    release_zips = args.release_zip or DEFAULT_RELEASE_ZIPS
    tasks_by_id = load_tasks(args.test_raw)
    urls = site_urls()
    logger.info("Using URLs: %s", urls)

    dbs = sorted(args.human_dir.glob("*/*_human.db"))
    if args.bucket:
        wanted = set(args.bucket)
        dbs = [d for d in dbs if d.parent.name in wanted]
    if not dbs:
        logger.error("No human DBs found under %s", args.human_dir)
        return 2

    plan: list[tuple[Path, dict]] = []
    wanted_ids: set[int] | None = None
    if args.task_ids:
        wanted_ids = {int(x) for x in args.task_ids.split(",") if x.strip()}
    for db in dbs:
        for row in iter_rows(db, args.task_id):
            if wanted_ids is not None and row["_task_id"] not in wanted_ids:
                continue
            plan.append((db, row))
    if args.limit:
        plan = plan[: args.limit]
    logger.info("Plan: %d rows across %d DBs", len(plan), len(dbs))

    from playwright.sync_api import sync_playwright
    pw = sync_playwright().start()
    browser = pw.chromium.launch(headless=True)

    llm_client = None
    if args.llm_extract:
        try:
            from llm_extract_answer import make_client  # type: ignore
        except ImportError:
            from experiments.offline_human.llm_extract_answer import make_client  # type: ignore
        llm_client = make_client(model=args.llm_model)
        logger.info("LLM-extract enabled with model=%s", args.llm_model)

    args.verdicts_out.parent.mkdir(parents=True, exist_ok=True)
    counters = Counter()
    success_per_bucket: defaultdict[str, list[int]] = defaultdict(list)

    is_subset = (args.task_id is not None
                 or args.task_ids is not None
                 or args.bucket is not None
                 or args.limit is not None)
    existing: dict[int, dict] = {}
    if is_subset and args.verdicts_out.exists():
        for line in open(args.verdicts_out):
            try:
                v = json.loads(line)
                existing[int(v["task_id"])] = v
            except Exception:  # noqa: BLE001
                continue
        logger.info("Subset run: preserving %d existing verdicts", len(existing))
    try:
        with open(args.verdicts_out, "w") as vfp:
            redo_ids = {row["_task_id"] for _, row in plan}
            for tid, v in existing.items():
                if tid not in redo_ids:
                    vfp.write(json.dumps(v) + "\n")
                    if v.get("success"):
                        counters["success"] += 1
                        success_per_bucket[v.get("bucket", "?")].append(tid)
                    counters[v.get("eval_status", "unknown")] += 1
            vfp.flush()
            for idx, (db, row) in enumerate(plan, 1):
                tid = row["_task_id"]
                bucket = db.parent.name
                task = tasks_by_id.get(tid)
                if task is None:
                    logger.warning("[%d/%d] task %s not in test.raw.json", idx, len(plan), tid)
                    continue
                blob = open_trace(release_zips, tid)
                if blob is None:
                    logger.warning("[%d/%d] no trace for task %s", idx, len(plan), tid)
                    continue
                v = evaluate_one(task, blob, urls, browser, args.auth_dir,
                                 llm_client=llm_client)
                v["bucket"] = bucket
                if not args.no_patch:
                    patch_metadata(db, row["_db_id"], v)
                vfp.write(json.dumps(v) + "\n")
                vfp.flush()

                counters[v["eval_status"]] += 1
                if v["success"]:
                    counters["success"] += 1
                    success_per_bucket[bucket].append(tid)

                logger.info("[%d/%d] %-30s task=%4d status=%s score=%s success=%s skip=%s wall=%.2fs",
                            idx, len(plan), bucket, tid, v["eval_status"],
                            v["score"], v["success"], v["skip_reasons"][:2],
                            v["wall_time_s"])
    finally:
        try:
            browser.close()
        finally:
            pw.stop()

    logger.info("\n=== summary ===")
    for k in ("scored", "partial", "no_eval_types", "fatal", "success"):
        logger.info("  %-15s %d", k, counters.get(k, 0))
    logger.info("  total          %d", len(plan))
    logger.info("\n=== verified-success per bucket ===")
    for b in sorted(success_per_bucket):
        ids = success_per_bucket[b]
        logger.info("  %-35s %3d : %s", b, len(ids), sorted(ids)[:15])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
