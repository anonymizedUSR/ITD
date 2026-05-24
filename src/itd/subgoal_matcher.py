"""Per-subgoal progress scoring.

    near_success_score(t) = |successful_subtasks(t)| / |subtasks(t)|
    failure_score(t)      = 1 - near_success_score(t)

A per-site milestone JSON (one of ``experiments/subgoals/<site>.json``) lists
the sub-tasks for every ``task_id`` of that site. Each sub-task has a
``check_type`` and one or more ``check_value`` strings; this module runs the
checks against a finished trajectory and returns ``(subgoals_hit,
subgoals_total)``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


VALID_CHECK_TYPES = frozenset(
    {"url_contains", "obs_contains", "action_verb", "action_contains"}
)


_LLM_FUZZY_ENABLED = os.getenv("SUBGOAL_LLM_FUZZY", "0") == "1"
_LLM_FUZZY_MODEL = os.getenv("SUBGOAL_LLM_FUZZY_MODEL", "openai/gpt-4o-mini")
_LLM_FUZZY_CLIENT = None
_FUZZY_CACHE: Dict[Tuple[str, str, str], bool] = {}


def load_subgoals(path: str | Path) -> Dict[int, List[Dict]]:
    """Return ``{task_id: [milestones]}`` from a per-site subgoal JSON file
    or from a directory of such files (one per site).
    """
    p = Path(path)
    if not p.exists():
        logger.warning("subgoals path not found: %s", path)
        return {}
    sources: List[Path]
    if p.is_dir():
        sources = sorted(p.glob("*.json"))
    else:
        sources = [p]
    index: Dict[int, List[Dict]] = {}
    for src in sources:
        try:
            raw = json.loads(src.read_text())
        except Exception as e:
            logger.warning("failed to load %s: %s", src, e)
            continue
        for key, entry in raw.items():
            try:
                tid = int(entry.get("task_id", key))
            except (TypeError, ValueError):
                continue
            subs = entry.get("subgoals") or []
            if isinstance(subs, list):
                index[tid] = subs
    return index


_ACTION_VERB_RE = re.compile(r"^([a-z_][a-z0-9_]*)")


def _verb_of(action: str) -> str:
    m = _ACTION_VERB_RE.match((action or "").strip().lower())
    return m.group(1) if m else ""


def _values(check_value) -> List[str]:
    if isinstance(check_value, str):
        return [check_value] if check_value.strip() else []
    if isinstance(check_value, (list, tuple)):
        return [v for v in check_value if isinstance(v, str) and v.strip()]
    return []


def _normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _llm_fuzzy_hit(answer: str, ref: str, intent: str) -> bool:
    if not (_LLM_FUZZY_ENABLED and answer and ref):
        return False
    key = (intent, ref, answer)
    if key in _FUZZY_CACHE:
        return _FUZZY_CACHE[key]
    global _LLM_FUZZY_CLIENT
    if _LLM_FUZZY_CLIENT is None:
        from src.clients import OpenRouterClient
        _LLM_FUZZY_CLIENT = OpenRouterClient(
            model=_LLM_FUZZY_MODEL, temperature=0.0, max_tokens=256,
        )
    msg = (
        "Grade the student's answer against a reference fragment of the "
        "expected answer. The student answer is correct iff it contains the "
        "reference information, even with different phrasing. End with one "
        "word: correct, incorrect, or partially_correct.\n"
        f"question: {intent}\n"
        f"reference: {ref}\n"
        f"student: {answer}"
    )
    try:
        verdict = _LLM_FUZZY_CLIENT.chat([
            {"role": "user", "content": msg},
        ]).lower()
    except Exception as e:
        logger.warning("llm_fuzzy failed: %s", e)
        _FUZZY_CACHE[key] = False
        return False
    hit = "correct" in verdict and "incorrect" not in verdict and "partially" not in verdict
    _FUZZY_CACHE[key] = hit
    return hit


# Trajectory is a list of (step_index, observation, action, output) tuples,
# matching what experiments/run_benchmark.py produces.

def _url_of(observation: str) -> str:
    if not observation:
        return ""
    for line in observation.splitlines()[:5]:
        line = line.strip()
        if line.lower().startswith("url:"):
            return line[4:].strip().lower()
    return ""


def _check(step: Tuple[int, str, str, str], check_type: str,
           values: Sequence[str]) -> bool:
    _, observation, action, output = step
    if check_type == "url_contains":
        urls = (_url_of(observation) + " " + _url_of(output or "")).lower()
        return any(v.lower() in urls for v in values)
    if check_type == "obs_contains":
        obs_l = (observation or "").lower()
        return any(v.lower() in obs_l for v in values)
    if check_type == "action_verb":
        verb = _verb_of(action)
        return any(verb == v.strip().lower() for v in values)
    if check_type == "action_contains":
        action_l = (action or "").lower()
        if any(v.lower() in action_l for v in values):
            return True
        norm = _normalize(action)
        return any(_normalize(v) in norm for v in values)
    return False


def _final_answer(trajectory: Sequence[Tuple[int, str, str, str]]) -> str:
    for _, _, action, _ in reversed(list(trajectory)):
        m = re.search(r"send_msg_to_user\(\s*[\"'](.*?)[\"']\s*\)", action or "", re.DOTALL)
        if m:
            return m.group(1).strip()
    return ""


def subgoals_hit(trajectory: Sequence[Tuple[int, str, str, str]],
                 milestones: Sequence[Dict],
                 intent: str = "") -> int:
    """Return how many milestones are satisfied by the trajectory."""
    hit = 0
    for sg in milestones:
        ct = (sg.get("check_type") or "").strip()
        if ct not in VALID_CHECK_TYPES:
            continue
        values = _values(sg.get("check_value"))
        if not values:
            continue
        if any(_check(step, ct, values) for step in trajectory):
            hit += 1
            continue
        if ct == "action_contains":
            answer = _final_answer(trajectory)
            if answer and any(_llm_fuzzy_hit(answer, v, intent) for v in values):
                hit += 1
    return hit


def progress_for_task(trajectory: Sequence[Tuple[int, str, str, str]],
                      task_id, subgoals_index: Dict[int, List[Dict]],
                      intent: str = "") -> Tuple[int, int]:
    """Lookup milestones for ``task_id`` and return ``(hit, total)``.

    Returns ``(0, 0)`` when the task has no decomposition — callers treat that
    as ``failure``.
    """
    tid = _parse_task_id(task_id)
    if tid is None:
        return 0, 0
    milestones = subgoals_index.get(tid) or []
    total = len(milestones)
    if total == 0:
        return 0, 0
    return subgoals_hit(trajectory, milestones, intent=intent), total


def _parse_task_id(value) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    try:
        return int(s)
    except ValueError:
        return None
