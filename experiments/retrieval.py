"""Retrieve operator wrapper.

The actual SQL/cosine work lives in :class:`src.itd.database.ITDDatabase`. This module is a thin convenience layer so the run-benchmark
driver doesn't need to know about embedding.
"""
from __future__ import annotations

from typing import List, Optional

from src.itd import ITDDatabase


def _ascii_bag_embed(text: str) -> List[float]:
    """A vocabulary-free embedding adequate for the SimJoin cosine fallback.

    Real embeddings (sentence-transformers etc.) are an implementation detail
    the spec leaves the embedder open. We use a small bag-of-characters vector so the
    fallback path stays self-contained.
    """
    text = (text or "").lower()
    vec = [0.0] * 96  # printable ASCII range 32..127
    for ch in text:
        c = ord(ch)
        if 32 <= c < 128:
            vec[c - 32] += 1.0
    return vec


def retrieve_traces(itd_db: ITDDatabase, task_family: str,
                    task_desc: str, n: int,
                    template_id: Optional[int] = None) -> List[dict]:
    """Run RetrieveAll and return per-row dicts the agent can read."""
    rows = itd_db.retrieve_all(
        task_family=task_family, n=n,
        template_id=template_id, task_desc=task_desc,
        embed_fn=_ascii_bag_embed,
    )
    out: List[dict] = []
    for r in rows:
        steps = itd_db.get_steps(r["trace_id"])
        out.append({
            "trace_id": r["trace_id"],
            "task_id": r["task_id"],
            "label": r["label"],
            "quality_category": r["quality_category"],
            "quality_score": r["quality_score"],
            "horizon": r["horizon"],
            "reward": r["reward"],
            "task_desc": r["task_desc"],
            "template_desc": r["template_desc"],
            "steps": [
                {"step_index": s["step_index"], "observation": s["observation"],
                 "action": s["action"], "output": s["output"]}
                for s in steps
            ],
        })
    return out
