"""Data access layer. Raw trials are insert-only; summaries live in separate tables."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from common import utc_now_iso
from database.db import TRIAL_COLUMNS, connect


class Repository:
    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.conn: sqlite3.Connection = connect(self.path)

    def close(self) -> None:
        self.conn.close()

    # ---- experiments
    def create_experiment(self, experiment_id: str, kind: str, **meta: Any) -> None:
        cols = {"experiment_id": experiment_id, "kind": kind, "started_at": utc_now_iso(), "status": "running"}
        for k, v in meta.items():
            cols[k] = json.dumps(v, default=str) if isinstance(v, (dict, list)) else v
        names = ",".join(cols)
        self.conn.execute(f"INSERT INTO experiments ({names}) VALUES ({','.join('?' * len(cols))})", list(cols.values()))
        self.conn.commit()

    def finish_experiment(self, experiment_id: str, status: str, notes: str | None = None) -> None:
        self.conn.execute("UPDATE experiments SET finished_at=?, status=?, notes=COALESCE(?, notes) WHERE experiment_id=?",
                          (utc_now_iso(), status, notes, experiment_id))
        self.conn.commit()

    def experiments_df(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM experiments ORDER BY started_at DESC", self.conn)

    # ---- trials (insert only)
    def insert_trial(self, row: dict[str, Any]) -> int:
        vals = [row.get(c) for c in TRIAL_COLUMNS]
        cur = self.conn.execute(f"INSERT INTO trials ({','.join(TRIAL_COLUMNS)}) VALUES ({','.join('?' * len(TRIAL_COLUMNS))})", vals)
        self.conn.commit()
        return int(cur.lastrowid)

    def trials_df(self, experiment_id: str | None = None, kind: str | None = None) -> pd.DataFrame:
        q = "SELECT t.*, e.kind AS experiment_kind FROM trials t JOIN experiments e USING(experiment_id)"
        conds, params = [], []
        if experiment_id:
            conds.append("t.experiment_id=?"); params.append(experiment_id)
        if kind:
            conds.append("e.kind=?"); params.append(kind)
        if conds:
            q += " WHERE " + " AND ".join(conds)
        return pd.read_sql_query(q + " ORDER BY t.id", self.conn, params=params)

    # ---- derived break-even tables
    def insert_curve(self, experiment_id: str, rows: list[dict[str, Any]]) -> None:
        self.conn.executemany(
            "INSERT INTO break_even_curve (experiment_id, task_id, repetitions, metric, agent_cumulative, software_cumulative, basis) "
            "VALUES (?,?,?,?,?,?,?)",
            [(experiment_id, r["task_id"], r["repetitions"], r["metric"], r["agent_cumulative"], r["software_cumulative"], r["basis"]) for r in rows])
        self.conn.commit()

    def insert_break_even_summary(self, experiment_id: str, rows: list[dict[str, Any]]) -> None:
        self.conn.executemany(
            "INSERT INTO break_even_summary (experiment_id, task_id, metric, break_even_tested, break_even_analytic, status, "
            "generation_cost, agent_per_run, software_per_run, note) VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(experiment_id, r["task_id"], r["metric"], r["break_even_tested"], r["break_even_analytic"], r["status"],
              r["generation_cost"], r["agent_per_run"], r["software_per_run"], r.get("note", "")) for r in rows])
        self.conn.commit()

    def curve_df(self, experiment_id: str | None = None) -> pd.DataFrame:
        q, p = "SELECT * FROM break_even_curve", []
        if experiment_id:
            q += " WHERE experiment_id=?"; p = [experiment_id]
        return pd.read_sql_query(q, self.conn, params=p)

    def break_even_summary_df(self, experiment_id: str | None = None) -> pd.DataFrame:
        q, p = "SELECT * FROM break_even_summary", []
        if experiment_id:
            q += " WHERE experiment_id=?"; p = [experiment_id]
        return pd.read_sql_query(q, self.conn, params=p)

    def count_trials(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0])
