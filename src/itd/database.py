"""Interaction Trace Database.

Task, Trace, Step, Experience and two lifecycle operators:

    Maintain(D, t, k)      Top-k retention per (task_family, quality_category)
    Retrieve(t, D, c, n)   SimJoin: filter -> exact template match -> cosine fallback
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


SCHEMA = """
CREATE TABLE IF NOT EXISTS Task (
    task_id        TEXT PRIMARY KEY,
    task_family    TEXT NOT NULL,
    template_id    INTEGER,
    template_desc  TEXT,
    task_desc      TEXT NOT NULL,
    parent_task    TEXT REFERENCES Task(task_id)
);
CREATE INDEX IF NOT EXISTS idx_task_template ON Task(task_family, template_id);

CREATE TABLE IF NOT EXISTS Trace (
    trace_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id          TEXT NOT NULL REFERENCES Task(task_id),
    actor            TEXT NOT NULL,
    label            TEXT NOT NULL CHECK (label IN ('success', 'failure')),
    reward           REAL NOT NULL,
    horizon          INTEGER NOT NULL,
    quality_score    REAL NOT NULL,
    quality_category TEXT NOT NULL
        CHECK (quality_category IN ('success', 'near_success', 'failure')),
    timestamp        DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_trace_partition
    ON Trace(task_id, quality_category, quality_score DESC);

CREATE TABLE IF NOT EXISTS Step (
    trace_id    INTEGER NOT NULL REFERENCES Trace(trace_id) ON DELETE CASCADE,
    step_index  INTEGER NOT NULL,
    observation TEXT,
    action      TEXT,
    output      TEXT,
    PRIMARY KEY (trace_id, step_index)
);

CREATE TABLE IF NOT EXISTS Experience (
    exp_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy    TEXT NOT NULL
        CHECK (strategy IN ('examples', 'rules', 'reflections')),
    synthesizer TEXT,
    prompt      TEXT,
    trace_ids   TEXT NOT NULL,
    description TEXT NOT NULL,
    timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP
);
"""


def success_score(reward: float, horizon: int) -> float:
    if horizon <= 0:
        return 0.0
    return float(reward) / float(horizon)


def near_success_score(subgoals_hit: int, subgoals_total: int) -> float:
    if subgoals_total <= 0:
        return 0.0
    return float(subgoals_hit) / float(subgoals_total)


def failure_score(subgoals_hit: int, subgoals_total: int) -> float:
    return 1.0 - near_success_score(subgoals_hit, subgoals_total)


_NEAR_SUCCESS_THRESHOLD = 0.5
def classify(label: str, reward: float, horizon: int,
             subgoals_hit: int, subgoals_total: int) -> Tuple[str, float]:
    if label == "success":
        return "success", success_score(reward, horizon)
    progress = near_success_score(subgoals_hit, subgoals_total)
    if progress > _NEAR_SUCCESS_THRESHOLD:
        return "near_success", progress
    return "failure", failure_score(subgoals_hit, subgoals_total)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class ITDDatabase:
    """Persistent ITD storage (SQLite)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def insert_task(self, task_id: str, task_family: str, task_desc: str,
                    template_id: Optional[int] = None,
                    template_desc: Optional[str] = None,
                    parent_task: Optional[str] = None) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO Task "
            "(task_id, task_family, template_id, template_desc, task_desc, parent_task) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (task_id, task_family, template_id, template_desc, task_desc, parent_task),
        )
        self.conn.commit()

    def insert_trace(self, task_id: str, actor: str, label: str,
                     reward: float, horizon: int,
                     steps: Iterable[Tuple[int, str, str, str]],
                     subgoals_hit: int = 0,
                     subgoals_total: int = 0) -> int:
        """Insert one Trace and its Step rows. Scores and categorizes the trace.

        ``steps`` is an iterable of (step_index, observation, action, output) tuples.
        Returns the new trace_id.
        """
        category, score = classify(label, reward, horizon, subgoals_hit, subgoals_total)
        cur = self.conn.execute(
            "INSERT INTO Trace "
            "(task_id, actor, label, reward, horizon, quality_score, quality_category) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (task_id, actor, label, reward, horizon, score, category),
        )
        trace_id = cur.lastrowid
        self.conn.executemany(
            "INSERT INTO Step (trace_id, step_index, observation, action, output) "
            "VALUES (?, ?, ?, ?, ?)",
            [(trace_id, idx, obs, act, out) for idx, obs, act, out in steps],
        )
        self.conn.commit()
        return trace_id

    def get_trace(self, trace_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM Trace WHERE trace_id = ?", (trace_id,)
        ).fetchone()

    def get_steps(self, trace_id: int) -> List[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM Step WHERE trace_id = ? ORDER BY step_index",
            (trace_id,),
        ).fetchall()

    def maintain(self, task_family: str, k: int) -> int:
        """Keep at most ``k`` traces per (task_family, quality_category)
        partition. Returns the number of traces deleted.
        """
        deleted = 0
        for category in ("success", "near_success", "failure"):
            losers = self.conn.execute(
                """
                SELECT trace_id FROM Trace
                WHERE quality_category = ?
                  AND task_id IN (SELECT task_id FROM Task WHERE task_family = ?)
                ORDER BY quality_score DESC, timestamp DESC
                """,
                (category, task_family),
            ).fetchall()
            for row in losers[k:]:
                self.conn.execute(
                    "DELETE FROM Step WHERE trace_id = ?", (row["trace_id"],)
                )
                self.conn.execute(
                    "DELETE FROM Trace WHERE trace_id = ?", (row["trace_id"],)
                )
                deleted += 1
        self.conn.commit()
        return deleted

    def retrieve(self, task_family: str, category: str, n: int,
                 template_id: Optional[int] = None,
                 task_desc: Optional[str] = None,
                 embed_fn=None) -> List[sqlite3.Row]:
        """SimJoin: filter by (task_family, quality_category), then prefer
        exact template_id matches; fall back to cosine similarity over
        template_desc if fewer than ``n`` exact matches.
        """
        # Exact-template-match stage.
        rows: List[sqlite3.Row] = []
        if template_id is not None:
            rows = self.conn.execute(
                """
                SELECT Trace.*, Task.task_family, Task.template_id, Task.template_desc, Task.task_desc
                FROM Trace JOIN Task ON Trace.task_id = Task.task_id
                WHERE Task.task_family = ?
                  AND Trace.quality_category = ?
                  AND Task.template_id = ?
                ORDER BY Trace.quality_score DESC
                LIMIT ?
                """,
                (task_family, category, template_id, n),
            ).fetchall()
        if len(rows) >= n or embed_fn is None or task_desc is None:
            return rows[:n]

        # Cosine fallback over remaining candidates.
        remaining_n = n - len(rows)
        excluded = {r["trace_id"] for r in rows}
        candidates = self.conn.execute(
            """
            SELECT Trace.*, Task.task_family, Task.template_id, Task.template_desc, Task.task_desc
            FROM Trace JOIN Task ON Trace.task_id = Task.task_id
            WHERE Task.task_family = ?
              AND Trace.quality_category = ?
            """,
            (task_family, category),
        ).fetchall()
        if not candidates:
            return rows
        query_vec = embed_fn(task_desc)
        scored = []
        for c in candidates:
            if c["trace_id"] in excluded:
                continue
            tmpl = c["template_desc"] or c["task_desc"]
            score = cosine(query_vec, embed_fn(tmpl))
            scored.append((score, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        rows = list(rows) + [c for _, c in scored[:remaining_n]]
        return rows

    def retrieve_all(self, task_family: str, n: int,
                     template_id: Optional[int] = None,
                     task_desc: Optional[str] = None,
                     embed_fn=None) -> List[sqlite3.Row]:
        out: List[sqlite3.Row] = []
        for category in ("success", "near_success", "failure"):
            out.extend(self.retrieve(
                task_family=task_family, category=category, n=n,
                template_id=template_id, task_desc=task_desc, embed_fn=embed_fn,
            ))
        return out

    def insert_experience(self, strategy: str, trace_ids: Sequence[int],
                          description: str,
                          synthesizer: Optional[str] = None,
                          prompt: Optional[str] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO Experience "
            "(strategy, synthesizer, prompt, trace_ids, description) "
            "VALUES (?, ?, ?, ?, ?)",
            (strategy, synthesizer, prompt, json.dumps(list(trace_ids)), description),
        )
        self.conn.commit()
        return cur.lastrowid
