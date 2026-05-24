from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))


from eval_trace_final_state import (  
    extract_final_state,
    parse_events,
    snapshot_to_html,
)
from llm_extract_answer import html_to_visible_text, make_client  

logger = logging.getLogger("llm_judge_traces")

DEFAULT_TRACE_DIR = REPO_ROOT / "itds/offline/trajectories/trajectories"
DEFAULT_VERDICTS_IN = [
    REPO_ROOT / "itds/offline_human/verdicts_trace_eval.jsonl",
    REPO_ROOT / "itds/offline_human/verdicts.jsonl",
    REPO_ROOT / "itds/offline_human/verdicts_manual.jsonl",
]
DEFAULT_VERDICTS_OUT = REPO_ROOT / "itds/offline_human/verdicts_llm_judge.jsonl"
DEFAULT_TEST_RAW = REPO_ROOT / "third_party/webarena/test.raw.json"



def open_trace_blob(trace_zip: Path) -> bytes | None:
    if not trace_zip.exists():
        return None
    with zipfile.ZipFile(trace_zip) as z:
        if "trace.trace" not in z.namelist():
            return None
        return z.read("trace.trace")


def open_network_blob(trace_zip: Path) -> bytes | None:
    if not trace_zip.exists():
        return None
    with zipfile.ZipFile(trace_zip) as z:
        if "trace.network" not in z.namelist():
            return None
        return z.read("trace.network")


def extract_network_log(blob: bytes | None,
                        max_requests: int = 80,
                        max_post_chars: int = 1500) -> list[str]:
    """Pull mutating HTTP requests (POST/PUT/PATCH/DELETE) from trace.network.

    Returns one human-readable line per request including method, URL,
    response status, and a flattened summary of form params (gold for
    proving a state mutation was actually submitted to the backend).
    """
    if not blob:
        return []
    out: list[str] = []
    for line in blob.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") != "resource-snapshot":
            continue
        snap = d.get("snapshot") or {}
        req = snap.get("request") or {}
        method = req.get("method", "")
        if method not in ("POST", "PUT", "PATCH", "DELETE"):
            continue
        url = req.get("url", "")
        status = (snap.get("response") or {}).get("status", "")
        post = req.get("postData") or {}
        # postData is sometimes a dict, sometimes a string. Pull params list.
        params_str = ""
        if isinstance(post, dict):
            params = post.get("params") or []
            if params:
                pieces = []
                for p in params:
                    if not isinstance(p, dict):
                        continue
                    name = str(p.get("name", ""))
                    val = str(p.get("value", ""))
                    if len(val) > 200:
                        val = val[:200] + "…"
                    pieces.append(f"{name}={val}")
                params_str = " | ".join(pieces)
            elif post.get("text"):
                params_str = str(post["text"])
        elif isinstance(post, str):
            params_str = post
        if len(params_str) > max_post_chars:
            params_str = params_str[:max_post_chars] + "…[truncated]"
        out.append(f"{method} {url[:140]}  -> {status}  | {params_str}")
        if len(out) >= max_requests:
            out.append(f"... [+more, truncated at {max_requests}]")
            break
    return out


def extract_intermediate_snapshots_text(events: list[dict],
                                        n: int = 4,
                                        max_chars_each: int = 2500) -> list[str]:
    """Sample N main-frame snapshots evenly across the trace and turn each
    into a short visible-text summary. Final snapshot already provided
    separately, so this returns earlier snapshots only.
    """
    if n <= 0:
        return []
    snaps = []
    for ev in events:
        if ev.get("type") != "frame-snapshot":
            continue
        s = ev.get("snapshot") or {}
        if s.get("isMainFrame"):
            snaps.append(s)
    if len(snaps) <= 1:
        return []
    earlier = snaps[:-1] 
    if not earlier:
        return []
    if len(earlier) <= n:
        picks = earlier
    else:
        step = len(earlier) / n
        picks = [earlier[int(i * step)] for i in range(n)]
    out: list[str] = []
    for s in picks:
        url = s.get("frameUrl") or ""
        html = snapshot_to_html(s)
        text = html_to_visible_text(html, max_chars=max_chars_each)
        out.append(f"@ {url}\n{text}")
    return out


def collect_screenshots(trace_zip: Path, k: int = 8,
                        max_bytes_each: int = 1_000_000,
                        keep_last: int = 2) -> list[str]:
    """Return up to ``k`` base64-encoded JPEGs sampled ACROSS the whole trace.

    Strategy: dedupe by sha1 (consecutive identical frames are dropped), then
    keep the last ``keep_last`` frames (final state) plus ``k - keep_last``
    evenly-spaced frames from the rest of the timeline. This shows the LLM
    the full progression of the task, not just the ending.
    """
    if not trace_zip.exists():
        return []
    with zipfile.ZipFile(trace_zip) as z:
        jpegs_with_t = []
        for n in z.namelist():
            if not (n.startswith("resources/page@") and n.endswith(".jpeg")):
                continue
            m = re.search(r"-(\d+\.\d+)\.jpeg$", n)
            if not m:
                continue
            jpegs_with_t.append((float(m.group(1)), n))
        jpegs_with_t.sort()
        # Dedupe consecutive identical sha1 (filename prefix differs by ts only,
        # but identical jpegs come from the screencast spamming frames; we
        # dedupe by file size as a cheap proxy then by content for ties).
        deduped: list[str] = []
        last_size = -1
        for _, n in jpegs_with_t:
            info = z.getinfo(n)
            if info.file_size == last_size:
                continue
            last_size = info.file_size
            deduped.append(n)
        if not deduped:
            return []
        # Pick `keep_last` final + evenly-spaced earlier ones.
        keep_last = max(0, min(keep_last, k))
        n_early = max(0, k - keep_last)
        early_pool = deduped[:-keep_last] if keep_last else deduped
        if n_early == 0 or not early_pool:
            picks = deduped[-keep_last:] if keep_last else []
        elif len(early_pool) <= n_early:
            picks = early_pool + deduped[-keep_last:]
        else:
            step = len(early_pool) / n_early
            picks_early = [early_pool[int(i * step)] for i in range(n_early)]
            picks = picks_early + deduped[-keep_last:]
        out: list[str] = []
        for name in picks:
            data = z.read(name)
            if len(data) > max_bytes_each:
                # Truncation would corrupt JPEG; just include if reasonable
                if len(data) > 4 * max_bytes_each:
                    continue
            out.append(base64.b64encode(data).decode("ascii"))
    return out


def extract_action_log(events: list[dict], max_actions: int = 200) -> list[str]:
    """Extract a human-readable list of every meaningful Playwright action
    the user performed, in order: navigations, clicks, fills, presses, etc.
    """
    out: list[str] = []
    for ev in events:
        if ev.get("type") != "before":
            continue
        api = ev.get("apiName", "")
        params = ev.get("params") or {}
        if api in ("frame.goto", "page.goto"):
            out.append(f"goto  {params.get('url', '')}")
        elif api in ("frame.click", "page.click", "locator.click"):
            sel = params.get("selector") or ""
            out.append(f"click {sel[:160]}")
        elif api in ("frame.fill", "page.fill", "locator.fill"):
            sel = params.get("selector") or ""
            v = params.get("value", "")
            out.append(f"fill  {sel[:120]}  <- {v!r}")
        elif api in ("frame.type", "page.type", "locator.type",
                     "keyboard.type"):
            sel = params.get("selector") or "keyboard"
            v = params.get("text", "")
            out.append(f"type  {sel[:120]}  <- {v!r}")
        elif api in ("frame.press", "page.press", "locator.press",
                     "keyboard.press"):
            sel = params.get("selector") or "keyboard"
            key = params.get("key", "")
            out.append(f"press {sel[:120]}  {key}")
        elif api in ("frame.selectOption", "locator.selectOption"):
            sel = params.get("selector") or ""
            v = params.get("values") or params.get("value")
            out.append(f"select {sel[:120]}  <- {v!r}")
        elif api in ("frame.check", "frame.uncheck", "locator.check",
                     "locator.uncheck"):
            sel = params.get("selector") or ""
            out.append(f"{api.split('.')[-1]} {sel[:160]}")
        elif api in ("frame.setInputFiles", "locator.setInputFiles"):
            sel = params.get("selector") or ""
            out.append(f"setInputFiles {sel[:120]}")
        if len(out) >= max_actions:
            out.append(f"... [+more, truncated at {max_actions}]")
            break
    return out



def load_verdicts(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    if not path.exists():
        return out
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            v = json.loads(line)
            tid = int(v["task_id"])
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            continue
        out[tid] = v
    return out


def is_already_success(verdicts_by_src: list[dict[int, dict]], tid: int) -> bool:
    for src in verdicts_by_src:
        v = src.get(tid)
        if v and v.get("success") is True:
            return True
    return False


def load_tasks(path: Path) -> dict[int, dict]:
    raw = json.loads(path.read_text())
    return {int(t["task_id"]): t for t in raw}


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

JUDGE_SYSTEM = """\
You are an expert grader for the WebArena benchmark. You will be shown:
- INTENT: the task instruction the human was given.
- EVAL_CRITERIA: the machine-checkable success criteria (verbatim from the
  benchmark config). This may include `url_match` (exact URL the user must
  end on), `string_match` (the answer they had to produce), and/or
  `program_html` (DOM/state assertions evaluated on a target page).
- ACTION_LOG: every Playwright action the user performed, in order.
- NETWORK_MUTATIONS: every POST/PUT/PATCH/DELETE the browser sent, with
  form params and HTTP response status. This is GROUND TRUTH for whether
  a state mutation was actually submitted to the backend.
- INTERMEDIATE_PAGE_TEXTS: visible text from earlier-state snapshots
  (use these to confirm the user filled fields correctly before submit).
- FINAL_URL: the URL the user was on when they ended the recording.
- TYPED_TEXTS: every value the user typed into form fields (best-effort).
- FINAL_PAGE_TEXT: visible text from the final captured DOM snapshot.
- (optional) SCREENSHOTS sampled across the whole task.

Decide whether the human SUCCESSFULLY completed the task. Judge based on
*observable evidence in the trace*. The benchmark's live state has drifted
since recording, so do NOT penalize for the final visible state being
stale or for replays failing — trust the recorded actions + network log.

Output STRICT JSON (no markdown fences) with exactly these keys:
{
  "verdict":   "success" | "fail" | "unclear",
  "confidence": 0.0..1.0,
  "reasoning":  "<=2 short sentences citing the specific evidence"
}

Guidance per evaluator type:

* `string_match`: search FINAL_PAGE_TEXT, TYPED_TEXTS, and INTERMEDIATE_
  PAGE_TEXTS for a value matching the criterion (must_include / fuzzy_match
  / exact_match). NOTE: WebArena's `clean_answer()` lowercases both the
  reference and the prediction before comparing, so BOTH `exact_match` and
  `must_include` are CASE-INSENSITIVE. "Good idea" == "good idea". For
  `fuzzy_match`, also accept semantic equivalence and rounding (e.g.
  `1.4 km` vs `1.4km`, `2 hours 58 min` vs `2h58min`).

* `url_match`: success only if FINAL_URL matches the reference URL modulo
  localhost/host substitution. Trailing slash differences are OK.

* `program_html` on STATE-MUTATING tasks (creating issues, posting
  comments, assigning users, changing settings, editing prices, updating
  addresses, etc.):
   - PRIMARY EVIDENCE: NETWORK_MUTATIONS. If you see the right POST/PUT to
     the right endpoint with the expected form params and a 2xx/3xx status,
     that is success — even if FINAL_PAGE_TEXT doesn't reflect the change
     (the page may not have reloaded, or the user navigated away).
   - SECONDARY: action sequence + intermediate snapshots showing the right
     fields were filled before submit.
   - Be generous on near-misses: typing a price as `27` vs `27.00`, or
     submitting from `/edit` vs being on `/view` after, is still success.
   - Real failures: wrong product/order ID, wrong field changed, never
     clicked Save (no mutating POST), or the POST returned 4xx/5xx.

* "unclear" only when evidence is genuinely ambiguous after considering ALL
  fields including network log and intermediate snapshots. Strongly prefer
  "success" or "fail".
"""

# Specialized prompt for OpenStreetMap tasks. WebArena's map evaluator uses
# `fuzzy_match` (LLM-based) for distances, durations, and addresses, so we
# must judge with the same generosity rather than literal substring matching.
JUDGE_SYSTEM_MAP_FUZZY = """\
You are an expert grader for the WebArena MAP (OpenStreetMap) tasks. Map
ground-truth answers are graded by `fuzzy_match`, which means semantic
equivalence — NOT literal substring matching. Be generous.

You will see INTENT, EVAL_CRITERIA (the reference answer), ACTION_LOG,
NETWORK_MUTATIONS, INTERMEDIATE_PAGE_TEXTS, FINAL_URL, TYPED_TEXTS,
FINAL_PAGE_TEXT, and SCREENSHOTS.

Specific map-task rules — count as SUCCESS when:

* DRIVING/WALKING/CYCLING TIMES & DISTANCES: accept any value within ±15%
  of the reference, OR within ±2 minutes / ±0.3 km absolute. Different
  routing engines give slightly different numbers — that's OK. The user
  picking a slightly different starting point on the same building is OK.

* ADDRESSES / PLACE NAMES: accept partial matches that identify the same
  real-world entity. "Pittsburgh International Airport" ≈ reference even
  if the full street/zip is missing. A nearby alternative business of the
  same category at roughly the right location counts (e.g. user picked
  one of several pharmacies near CMU when the reference picked a
  different one — only fail if the user's choice is clearly wrong, e.g.
  outside the requested radius or in the wrong city).

* MULTI-MODAL ROUTES (walk + drive): if the user clearly captured BOTH
  segments at some point in the trace (in screenshots / intermediate
  snapshots / final page), accept the sum even if FINAL_PAGE_TEXT only
  shows one segment. The trace evolves over time.

* TRANSPORT-MODE COMPARISONS: if the user obtained the times in the
  required modes at any point (visible in any snapshot/screenshot), count
  it. They don't need to type a final answer; the map UI showing the
  number is the answer.

* COORDINATES / LAT-LON: accept ±0.001 degrees. "40.4511, -79.9334" ≈
  "40.451, -79.933".

* SEARCH RESULTS: if the user reached a node/way page for the right
  entity (URL contains node/<id> or way/<id> matching the reference, OR
  page text shows the right name), it's success — they don't need to
  type the answer.

Only fail when:
* The user clearly chose the wrong entity (wrong city, wrong category,
  outside the requested radius).
* The required mode/transport was never used (e.g. task asks for walking
  time, user only got driving time and never switched).
* The numeric value is clearly off (>15% AND >2min/>0.3km).

Output STRICT JSON: {"verdict": "success"|"fail"|"unclear",
"confidence": 0.0..1.0, "reasoning": "<=2 sentences citing evidence"}.
Strongly prefer success/fail over unclear.
"""

JUDGE_USER_TEMPLATE = """\
TASK_ID: {task_id}
SITE: {site}
INTENT: {intent}

EVAL_CRITERIA (JSON):
{eval_criteria}

ACTION_LOG ({n_actions} actions, in order):
{action_log}

NETWORK_MUTATIONS ({n_net} POST/PUT/PATCH/DELETE requests with form params and response status):
{network_log}

INTERMEDIATE_PAGE_TEXTS ({n_inter} earlier-state snapshots):
{intermediate}

FINAL_URL: {final_url}

TYPED_TEXTS ({n_typed}):
{typed_texts}

FINAL_PAGE_TEXT (truncated):
---
{final_text}
---
"""


def build_user_message(task: dict, final_url: str | None, final_html: str,
                       typed_texts: list[str],
                       action_log: list[str],
                       network_log: list[str],
                       intermediate: list[str],
                       screenshots: list[str],
                       max_text_chars: int,
                       full_html: bool = False) -> Any:
    intent = task.get("intent", "")
    eval_block = task.get("eval", {})
    typed_join = "\n".join(f"  - {t!r}" for t in typed_texts[:20]) or "  (none)"
    action_join = "\n".join(f"  {i+1:>3}. {a}" for i, a in enumerate(action_log)) or "  (none)"
    network_join = "\n".join(f"  {i+1:>2}. {n}" for i, n in enumerate(network_log)) or "  (none)"
    inter_join = (
        "\n\n".join(f"--- snapshot {i+1} ---\n{s}" for i, s in enumerate(intermediate))
        or "  (none)"
    )
    final_text = (final_html[:max_text_chars] if full_html
                  else html_to_visible_text(final_html, max_chars=max_text_chars))
    body = JUDGE_USER_TEMPLATE.format(
        task_id=task.get("task_id"),
        site=(task.get("sites") or ["?"])[0],
        intent=intent,
        eval_criteria=json.dumps(eval_block, ensure_ascii=False, indent=2),
        action_log=action_join,
        n_actions=len(action_log),
        network_log=network_join,
        n_net=len(network_log),
        intermediate=inter_join,
        n_inter=len(intermediate),
        final_url=final_url or "(unknown)",
        n_typed=len(typed_texts),
        typed_texts=typed_join,
        final_text=final_text or "(empty)",
    )
    if not screenshots:
        return body
    # Multimodal content list (OpenAI/OpenRouter format).
    parts: list[dict] = [{"type": "text", "text": body}]
    for b64 in screenshots:
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
    return parts


# --------------------------------------------------------------------------- #
# LLM call
# --------------------------------------------------------------------------- #

_JSON_RE = re.compile(r"\{[\s\S]*\}")


def parse_judge_response(text: str) -> dict:
    text = (text or "").strip()
    # Strip markdown fences if any.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    m = _JSON_RE.search(text)
    if not m:
        raise ValueError(f"no JSON object found in: {text[:200]!r}")
    obj = json.loads(m.group(0))
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in ("success", "fail", "unclear"):
        raise ValueError(f"bad verdict {verdict!r}")
    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    return {
        "verdict": verdict,
        "confidence": max(0.0, min(1.0, conf)),
        "reasoning": str(obj.get("reasoning", ""))[:600],
    }


def judge_one(client, task: dict, trace_zip: Path,
              vision: bool, n_screenshots: int,
              max_text_chars: int,
              system_prompt: str = JUDGE_SYSTEM,
              full_html: bool = False,
              screenshot_max_bytes: int = 1_000_000) -> dict:
    blob = open_trace_blob(trace_zip)
    if blob is None:
        return {
            "verdict": "unclear",
            "confidence": 0.0,
            "reasoning": "no trace file",
            "error": "no_trace",
        }
    events = parse_events(blob)
    state = extract_final_state(events)
    final_html = snapshot_to_html(state.get("snapshot") or {})
    typed = state.get("typed_texts") or []
    action_log = extract_action_log(events)
    network_log = extract_network_log(open_network_blob(trace_zip))
    intermediate = extract_intermediate_snapshots_text(events, n=4)

    screenshots = []
    if vision and n_screenshots > 0:
        try:
            screenshots = collect_screenshots(
                trace_zip, k=n_screenshots,
                max_bytes_each=screenshot_max_bytes,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("screenshot extract failed for %s: %s",
                           trace_zip.name, e)

    user_msg = build_user_message(
        task=task,
        final_url=state.get("final_url"),
        final_html=final_html,
        typed_texts=typed,
        action_log=action_log,
        network_log=network_log,
        intermediate=intermediate,
        screenshots=screenshots,
        max_text_chars=max_text_chars,
        full_html=full_html,
    )

    try:
        resp = client.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ])
        raw = (resp.content or "").strip()
    except Exception as e:  # noqa: BLE001
        return {
            "verdict": "unclear",
            "confidence": 0.0,
            "reasoning": f"llm_error: {type(e).__name__}: {str(e)[:160]}",
            "error": "llm_error",
        }

    try:
        parsed = parse_judge_response(raw)
    except Exception as e:  # noqa: BLE001
        return {
            "verdict": "unclear",
            "confidence": 0.0,
            "reasoning": f"parse_error: {e}",
            "raw": raw[:400],
            "error": "parse_error",
        }

    parsed["final_url"] = state.get("final_url")
    parsed["n_typed_texts"] = len(typed)
    parsed["n_actions"] = len(action_log)
    parsed["n_network_mutations"] = len(network_log)
    parsed["n_intermediate"] = len(intermediate)
    parsed["used_screenshots"] = len(screenshots)
    return parsed


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    ap.add_argument("--test-raw", type=Path, default=DEFAULT_TEST_RAW)
    ap.add_argument("--verdicts-in", action="append", type=Path, default=None,
                    help="Existing verdict JSONL files. Tasks already marked "
                         "success in any of these are skipped. Repeatable.")
    ap.add_argument("--out", type=Path, default=DEFAULT_VERDICTS_OUT,
                    help="Output JSONL path (append mode).")
    ap.add_argument("--task-ids", default=None,
                    help="Comma-separated subset of task_ids.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default="openai/gpt-4o-mini",
                    help="OpenRouter model id (use a vision-capable one if "
                         "--vision is set, e.g. openai/gpt-4o-mini, "
                         "anthropic/claude-3.5-sonnet).")
    ap.add_argument("--vision", action="store_true",
                    help="Also send the last N trace screenshots.")
    ap.add_argument("--screenshots", type=int, default=8,
                    help="Total screenshots to include with --vision (sampled "
                         "across the whole trace, with last 2 always kept).")
    ap.add_argument("--max-text-chars", type=int, default=18000,
                    help="Cap on FINAL_PAGE_TEXT chars sent to the LLM.")
    ap.add_argument("--force", action="store_true",
                    help="Re-judge even if a verdict already exists in --out.")
    ap.add_argument("--map-fuzzy", action="store_true",
                    help="Use the lenient OpenStreetMap fuzzy_match prompt "
                         "(distances/times/addresses graded semantically).")
    ap.add_argument("--full-html", action="store_true",
                    help="Send raw final HTML (truncated) instead of "
                         "visible-text-only — catches aria-labels and "
                         "hidden fields the visible text misses.")
    ap.add_argument("--screenshot-max-bytes", type=int, default=1_000_000,
                    help="Max bytes per screenshot (default 1 MB).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the plan and exit without calling the LLM.")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    if not args.verdicts_in:
        args.verdicts_in = [p for p in DEFAULT_VERDICTS_IN if p.exists()]
    verdict_srcs = [load_verdicts(p) for p in args.verdicts_in]
    for p, m in zip(args.verdicts_in, verdict_srcs):
        logger.info("loaded %d verdicts from %s", len(m), p)

    already_judged = load_verdicts(args.out)
    logger.info("already judged in %s: %d", args.out, len(already_judged))

    tasks = load_tasks(args.test_raw)

    trace_files = {int(p.stem.replace(".trace", "")): p
                   for p in args.trace_dir.glob("*.trace.zip")}
    logger.info("found %d trace files under %s", len(trace_files), args.trace_dir)

    if args.task_ids:
        wanted = {int(x) for x in args.task_ids.split(",") if x.strip()}
        candidates = sorted(t for t in wanted if t in trace_files)
    else:
        candidates = sorted(
            tid for tid in trace_files
            if not is_already_success(verdict_srcs, tid)
        )
    if not args.force:
        candidates = [t for t in candidates if t not in already_judged]
    if args.limit:
        candidates = candidates[: args.limit]

    logger.info("planning to judge %d tasks", len(candidates))
    if args.dry_run:
        for tid in candidates[:30]:
            logger.info("  - task %s", tid)
        if len(candidates) > 30:
            logger.info("  ... +%d more", len(candidates) - 30)
        return 0
    if not candidates:
        logger.info("nothing to do.")
        return 0

    client = make_client(model=args.model)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_success = n_fail = n_unclear = n_error = 0
    t_start = time.time()
    with open(args.out, "a") as fp:
        for i, tid in enumerate(candidates, 1):
            task = tasks.get(tid)
            if task is None:
                logger.warning("task %s not in test.raw.json, skipping", tid)
                continue
            t0 = time.time()
            res = judge_one(
                client=client,
                task=task,
                trace_zip=trace_files[tid],
                vision=args.vision,
                n_screenshots=args.screenshots,
                max_text_chars=args.max_text_chars,
                system_prompt=(JUDGE_SYSTEM_MAP_FUZZY if args.map_fuzzy
                               else JUDGE_SYSTEM),
                full_html=args.full_html,
                screenshot_max_bytes=args.screenshot_max_bytes,
            )
            res["task_id"] = tid
            res["model"] = args.model
            res["wall_time_s"] = round(time.time() - t0, 2)
            fp.write(json.dumps(res, ensure_ascii=False) + "\n")
            fp.flush()
            v = res["verdict"]
            if "error" in res:
                n_error += 1
            if v == "success":
                n_success += 1
            elif v == "fail":
                n_fail += 1
            else:
                n_unclear += 1
            elapsed = time.time() - t_start
            rate = i / max(elapsed, 1e-6)
            eta = (len(candidates) - i) / max(rate, 1e-6)
            logger.info(
                "[%d/%d] task=%s -> %-7s conf=%.2f (%.1fs)  | "
                "S=%d F=%d U=%d E=%d  ETA %.0fs",
                i, len(candidates), tid, v, res.get("confidence", 0.0),
                res["wall_time_s"], n_success, n_fail, n_unclear, n_error, eta,
            )
    logger.info("done. wrote to %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
