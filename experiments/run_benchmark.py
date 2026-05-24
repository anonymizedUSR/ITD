"""ITD benchmark runner.

Drives the WebArena tasks of a chosen site, runs the agent, and writes Task /
Trace / Step rows into the ITD. When ``--mode evaluate`` is
selected, an Experience row is also persisted (Algorithm 1).

The flags correspond 1:1 to the core ITD concepts:

    --maintenance {offline,online,hybrid}    maintenance approaches
    --retrieval-mode {on_demand,failure_triggered}  retrieval modes
    --reuse-format {examples,rules,reflections,all} reuse strategies
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

# Repo root → src and third_party importable.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_THIRD = _REPO_ROOT / "third_party"
if _THIRD.exists() and str(_THIRD) not in sys.path:
    sys.path.insert(0, str(_THIRD))

load_dotenv()

# Route the DemoAgent's bare ``OpenAI()`` calls through OpenRouter.
os.environ.setdefault("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
if "OPENROUTER_API_KEY" in os.environ and "OPENAI_API_KEY" not in os.environ:
    os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]

for _site in ("SHOPPING", "SHOPPING_ADMIN", "REDDIT", "GITLAB",
              "WIKIPEDIA", "MAP", "HOMEPAGE"):
    _wa = f"WA_{_site}"
    if _wa not in os.environ and _site in os.environ:
        os.environ[_wa] = os.environ[_site]

import gymnasium as gym
import browsergym.webarena  # noqa: F401  (registers envs)

from src.agents import DemoAgent, InjectedAgent  # noqa: E402
from src.clients.openrouter_client import resolve_model  # noqa: E402
from src.itd import ITDDatabase  # noqa: E402
from src.itd.subgoal_matcher import load_subgoals, progress_for_task  # noqa: E402

from experiments.retrieval import retrieve_traces  # noqa: E402
from experiments.synthesizer import synthesize_experience  # noqa: E402


logger = logging.getLogger("run_benchmark")

SITES = ("shopping", "shopping_admin", "reddit", "gitlab", "map")



def load_webarena_tasks(site: Optional[str] = None,
                        cross_site: Optional[str] = None) -> List[dict]:
    """Return the WebArena tasks (test.raw.json) filtered by site/cross-site."""
    tasks_path = _REPO_ROOT / "third_party" / "webarena" / "test.raw.json"
    with tasks_path.open() as f:
        tasks = json.load(f)
    if cross_site:
        wanted = set(cross_site.split("+"))
        return [t for t in tasks if set(t.get("sites", [])) == wanted]
    if site:
        return [t for t in tasks
                if t.get("sites") == [site]
                or (len(t.get("sites", [])) == 1 and t["sites"][0] == site)]
    return tasks



def run_episode(task: dict, model_name: str, max_steps: int,
                injected_context: str = "",
                headless: bool = True) -> dict:
    """Run one WebArena task end-to-end. Returns a dict with the trajectory."""
    env_id = f"browsergym/webarena.{task['task_id']}"
    env = gym.make(env_id, headless=headless, timeout=240_000,
                   action_mapping=None)
    obs, _ = env.reset()

    if injected_context:
        agent = InjectedAgent(model_name=resolve_model(model_name),
                              injected_context=injected_context)
    else:
        agent = DemoAgent(model_name=resolve_model(model_name))

    steps: List[tuple] = []
    reward = 0.0
    label = "failure"

    for step_idx in range(max_steps):
        pre_obs = agent.obs_preprocessor(obs)
        try:
            action_str, _info = agent.get_action(pre_obs)
        except Exception as e:
            logger.warning("[%s] agent error step %d: %s",
                           task["task_id"], step_idx, e)
            break

        steps.append((step_idx, pre_obs["axtree_txt"], action_str, ""))

        try:
            obs, step_reward, terminated, truncated, _ = env.step(action_str)
        except Exception as e:
            logger.warning("[%s] env.step error: %s", task["task_id"], e)
            break

        reward = max(reward, float(step_reward or 0.0))
        if terminated or truncated:
            break

    env.close()
    if reward > 0:
        label = "success"

    return {
        "task_id": task["task_id"],
        "label": label,
        "reward": reward,
        "horizon": len(steps),
        "steps": steps,
    }


def persist(itd_db: ITDDatabase, task: dict, traj: dict,
            actor: str, subgoals_hit: int = 0,
            subgoals_total: int = 0) -> int:
    site = task.get("sites", [""])[0] if task.get("sites") else ""
    itd_db.insert_task(
        task_id=str(task["task_id"]),
        task_family=site,
        template_id=task.get("intent_template_id"),
        template_desc=task.get("intent_template"),
        task_desc=task.get("intent", ""),
    )
    return itd_db.insert_trace(
        task_id=str(task["task_id"]),
        actor=actor,
        label=traj["label"],
        reward=traj["reward"],
        horizon=traj["horizon"],
        steps=traj["steps"],
        subgoals_hit=subgoals_hit,
        subgoals_total=subgoals_total,
    )


def run(args: argparse.Namespace) -> None:
    tasks = load_webarena_tasks(site=args.site, cross_site=args.cross_site)
    if args.limit:
        tasks = tasks[:args.limit]
    logger.info("loaded %d tasks", len(tasks))

    itd_db = ITDDatabase(args.itd_path) if args.itd_path else None
    actor = args.actor or f"agent-{resolve_model(args.model).split('/')[-1]}"
    subgoals_index = load_subgoals(args.subgoals_path) if args.subgoals_path else {}
    if not subgoals_index and args.subgoals_dir:
        site_or_combo = args.cross_site and "cross_site" or (args.site or "")
        candidate = Path(args.subgoals_dir) / f"{site_or_combo}.json"
        if candidate.exists():
            subgoals_index = load_subgoals(candidate)
        else:
            subgoals_index = load_subgoals(args.subgoals_dir)
    n_success = 0

    for task in tasks:
        task_id = str(task["task_id"])
        template_id = task.get("intent_template_id")
        site = task.get("sites", [""])[0]
        injected = ""
        synth_meta = None

        if args.mode == "evaluate" and itd_db is not None:
            if args.retrieval_mode == "on_demand":
                traces = retrieve_traces(
                    itd_db, task_family=site, template_id=template_id,
                    task_desc=task.get("intent", ""), n=args.k,
                )
                if traces:
                    injected, synth_meta = synthesize_experience(
                        traces=traces, strategy=args.reuse_format,
                        synthesizer_model=args.synthesizer,
                    )

        traj = run_episode(task, model_name=args.model,
                           max_steps=args.max_steps,
                           injected_context=injected,
                           headless=not args.show_browser)

        if (args.mode == "evaluate" and traj["label"] == "failure"
                and args.retrieval_mode == "failure_triggered"
                and itd_db is not None and not injected):
            traces = retrieve_traces(
                itd_db, task_family=site, template_id=template_id,
                task_desc=task.get("intent", ""), n=args.k,
            )
            if traces:
                injected, synth_meta = synthesize_experience(
                    traces=traces, strategy=args.reuse_format,
                    synthesizer_model=args.synthesizer,
                )
                traj = run_episode(task, model_name=args.model,
                                   max_steps=args.max_steps,
                                   injected_context=injected,
                                   headless=not args.show_browser)

        if traj["label"] == "success":
            n_success += 1

        if itd_db is not None:
            hit, total = progress_for_task(
                traj["steps"], task_id, subgoals_index,
                intent=task.get("intent", ""),
            ) if subgoals_index else (0, 0)
            trace_id = persist(itd_db, task, traj, actor=actor,
                               subgoals_hit=hit, subgoals_total=total)
            if synth_meta is not None:
                itd_db.insert_experience(
                    strategy=synth_meta["strategy"],
                    synthesizer=synth_meta.get("synthesizer"),
                    prompt=synth_meta.get("prompt"),
                    trace_ids=synth_meta["trace_ids"] + [trace_id],
                    description=injected,
                )

            if args.maintenance in ("online", "hybrid"):
                itd_db.maintain(task_family=site, k=args.k)

        logger.info("[%s] %s reward=%s horizon=%d  running %d/%d",
                    task_id, traj["label"], traj["reward"], traj["horizon"],
                    n_success, len(tasks))

    if itd_db is not None:
        itd_db.close()
    print(f"DONE: {n_success}/{len(tasks)} success ({100*n_success/max(1,len(tasks)):.1f}%)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ITD benchmark runner.")

    p.add_argument("--mode", choices=("populate", "evaluate"), default="populate",
                   help="populate: run agent without retrieval, just store traces. "
                        "evaluate: retrieve experiences and run with ITD guidance.")
    p.add_argument("--maintenance", choices=("offline", "online", "hybrid"),
                   default="offline",
                   help="Maintenance approach. 'offline' = ITD frozen; "
                        "'online' = Maintain() runs after each trace; 'hybrid' = both.")
    p.add_argument("--retrieval-mode", choices=("on_demand", "failure_triggered"),
                   default="on_demand",
                   help="Retrieval timing.")
    p.add_argument("--reuse-format", choices=("examples", "rules", "reflections", "all"),
                   default="examples", help="Reuse strategy.")

    p.add_argument("--site", choices=SITES, default=None,
                   help="WebArena site to filter tasks by.")
    p.add_argument("--cross-site", default=None,
                   help="Cross-site combo (e.g. 'gitlab+reddit') from Table 2.")
    p.add_argument("--limit", type=int, default=None,
                   help="Cap the number of tasks (smoke runs).")

    p.add_argument("--model", required=True,
                   help="Backbone model alias (e.g. 'qwen72b') or OpenRouter id.")
    p.add_argument("--synthesizer", default=None,
                   help="Synthesizer model for Rules/Reflections. Default: same as --model.")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--max-steps", type=int, default=30)

    p.add_argument("--itd-path", default=None,
                   help="Path to the ITD .db file. Required for populate/evaluate persistence.")
    p.add_argument("--k", type=int, default=3,
                   help="Storage budget per (task_family, quality_category) "
                        "(maintenance) and retrieval budget per category.")
    p.add_argument("--actor", default=None,
                   help="Actor identifier stored in Trace.actor. Default: derived from --model.")
    p.add_argument("--subgoals-path", default=None,
                   help="Per-site milestone JSON (one of experiments/subgoals/<site>.json). "
                        "Needed for the near_success category; without it every failure "
                        "lands in the 'failure' partition.")
    p.add_argument("--subgoals-dir", default=None,
                   help="Directory containing per-site subgoal JSONs. The site is "
                        "resolved from --site / --cross-site. Overridden by "
                        "--subgoals-path when both are set.")

    p.add_argument("--show-browser", action="store_true",
                   help="Run headed (debugging).")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.synthesizer is None:
        args.synthesizer = args.model
    run(args)


if __name__ == "__main__":
    main()
