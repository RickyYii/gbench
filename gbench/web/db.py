# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SQLite WAL persistence for gbench-web jobs, leases, and runs index."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from gbench.web.schemas import JobSpec

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    position INTEGER NOT NULL,
    mode TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    argv_json TEXT NOT NULL,
    results_dir TEXT NOT NULL,
    run_id TEXT,
    pid INTEGER,
    pgid INTEGER,
    proc_start_ticks INTEGER,
    exit_code INTEGER,
    error TEXT,
    gcs_status TEXT NOT NULL DEFAULT 'none',
    gcs_uri TEXT,
    gcs_error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS leases (
    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    gpu_uuids_json TEXT NOT NULL,
    server_port INTEGER,
    docker_subnets INTEGER NOT NULL DEFAULT 0,
    acquired_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs_index (
    run_id TEXT PRIMARY KEY,
    dedup_key TEXT UNIQUE,
    source TEXT NOT NULL,
    local_path TEXT,
    gcs_prefix TEXT,
    host TEXT,
    started_at TEXT,
    gbench_commit TEXT,
    models_json TEXT NOT NULL DEFAULT '[]',
    tags_json TEXT NOT NULL DEFAULT '[]',
    benchmark_mode TEXT,
    summary_json TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_pos
    ON jobs (status, priority DESC, position ASC);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobDatabase:
    """Thread-safe parameterized SQLite WAL repository."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            cols = {
                r["name"]
                for r in self._conn.execute("PRAGMA table_info(jobs);")
            }
            if "proc_start_ticks" not in cols:
                self._conn.execute(
                    "ALTER TABLE jobs ADD COLUMN proc_start_ticks INTEGER;"
                )
            if "gcs_error" not in cols:
                self._conn.execute(
                    "ALTER TABLE jobs ADD COLUMN gcs_error TEXT;"
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else ""

    @staticmethod
    def _row_to_job(
        row: sqlite3.Row, lease: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "status": row["status"],
            "priority": row["priority"],
            "position": row["position"],
            "mode": row["mode"],
            "spec": json.loads(row["spec_json"]),
            "argv": json.loads(row["argv_json"]),
            "results_dir": row["results_dir"],
            "run_id": row["run_id"],
            "pid": row["pid"],
            "pgid": row["pgid"],
            "proc_start_ticks": row["proc_start_ticks"],
            "exit_code": row["exit_code"],
            "error": row["error"],
            "gcs_status": row["gcs_status"],
            "gcs_uri": row["gcs_uri"],
            "gcs_error": row["gcs_error"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "lease": lease,
        }

    @staticmethod
    def _row_to_lease(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "gpu_uuids": json.loads(row["gpu_uuids_json"]),
            "server_port": row["server_port"],
            "docker_subnets": row["docker_subnets"],
            "acquired_at": row["acquired_at"],
        }

    def create_job(
        self,
        spec: JobSpec,
        argv: List[str],
        results_dir: str,
        priority: int = 0,
    ) -> Dict[str, Any]:
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        gcs_status = "pending" if spec.gcs_sync else "none"
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                pos_row = self._conn.execute(
                    "SELECT COALESCE(MAX(position), 0) + 1 FROM jobs"
                ).fetchone()
                position = int(pos_row[0]) if pos_row else 1
                self._conn.execute(
                    "INSERT INTO jobs ("
                    "id, status, priority, position, mode, spec_json, "
                    "argv_json, results_dir, gcs_status, created_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        job_id,
                        "queued",
                        int(priority),
                        position,
                        spec.mode,
                        spec.model_dump_json(),
                        json.dumps(argv),
                        str(results_dir),
                        gcs_status,
                        now,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        job = self.get_job(job_id)
        assert job is not None
        return job

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            lease_row = self._conn.execute(
                "SELECT * FROM leases WHERE job_id = ?", (job_id,)
            ).fetchone()
            lease = self._row_to_lease(lease_row) if lease_row else None
            return self._row_to_job(row, lease)

    def list_jobs(
        self, status: Optional[str] = None, limit: int = 200
    ) -> List[Dict[str, Any]]:
        with self._lock:
            leases_map = {
                r["job_id"]: self._row_to_lease(r)
                for r in self._conn.execute("SELECT * FROM leases").fetchall()
            }
            if status is not None:
                rows = self._conn.execute(
                    "SELECT * FROM jobs WHERE status = ? "
                    "ORDER BY priority DESC, position ASC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM jobs "
                    "ORDER BY created_at DESC, position DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [
                self._row_to_job(r, leases_map.get(r["id"])) for r in rows
            ]

    def list_queued_jobs(self) -> List[Dict[str, Any]]:
        return self.list_jobs(status="queued", limit=500)

    def mark_running(
        self,
        job_id: str,
        pid: Optional[int],
        pgid: Optional[int],
        proc_start_ticks: Optional[int] = None,
    ) -> None:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status = ?, pid = ?, pgid = ?, "
                "proc_start_ticks = ?, "
                "started_at = COALESCE(started_at, ?) WHERE id = ?",
                ("running", pid, pgid, proc_start_ticks, now, job_id),
            )

    def update_pid(
        self,
        job_id: str,
        pid: int,
        pgid: int,
        proc_start_ticks: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET pid = ?, pgid = ?, proc_start_ticks = ? "
                "WHERE id = ?",
                (pid, pgid, proc_start_ticks, job_id),
            )

    def update_run_id(self, job_id: str, run_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET run_id = ? WHERE id = ?",
                (run_id, job_id),
            )

    def claimed_run_ids(
        self, exclude_job_id: Optional[str] = None
    ) -> set[str]:
        with self._lock:
            if exclude_job_id:
                rows = self._conn.execute(
                    "SELECT run_id FROM jobs "
                    "WHERE run_id IS NOT NULL AND id != ?",
                    (exclude_job_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT run_id FROM jobs WHERE run_id IS NOT NULL"
                ).fetchall()
            return {str(r["run_id"]) for r in rows if r["run_id"]}

    def mark_finished(
        self,
        job_id: str,
        status: str,
        exit_code: Optional[int],
        error: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> None:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status = ?, exit_code = ?, error = ?, "
                "run_id = COALESCE(?, run_id), finished_at = ? WHERE id = ?",
                (status, exit_code, error, run_id, now, job_id),
            )

    def update_gcs_status(
        self,
        job_id: str,
        gcs_status: str,
        gcs_uri: Optional[str] = None,
        gcs_error: Optional[str] = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET gcs_status = ?, "
                "gcs_uri = COALESCE(?, gcs_uri), "
                "gcs_error = ? WHERE id = ?",
                (gcs_status, gcs_uri, gcs_error, job_id),
            )

    def reorder_queued_jobs(self, job_ids: List[str]) -> List[Dict[str, Any]]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                queued_rows = self._conn.execute(
                    "SELECT id FROM jobs WHERE status = ? "
                    "ORDER BY priority DESC, position ASC",
                    ("queued",),
                ).fetchall()
                queued_ids = [r["id"] for r in queued_rows]
                queued_set = set(queued_ids)
                ordered = [jid for jid in job_ids if jid in queued_set]
                for jid in queued_ids:
                    if jid not in ordered:
                        ordered.append(jid)
                for idx, jid in enumerate(ordered, start=1):
                    self._conn.execute(
                        "UPDATE jobs SET position = ?, priority = 0 "
                        "WHERE id = ? AND status = ?",
                        (idx, jid, "queued"),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self.list_queued_jobs()

    def acquire_lease(
        self,
        job_id: str,
        gpu_uuids: List[str],
        server_port: Optional[int],
        docker_subnets: int = 0,
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO leases ("
                "job_id, gpu_uuids_json, server_port, docker_subnets, "
                "acquired_at"
                ") VALUES (?, ?, ?, ?, ?)",
                (
                    job_id,
                    json.dumps(gpu_uuids),
                    server_port,
                    int(docker_subnets),
                    now,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM leases WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert row is not None
            return self._row_to_lease(row)

    def release_lease(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM leases WHERE job_id = ?", (job_id,)
            )

    def release_orphaned_leases(self) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM leases WHERE job_id NOT IN "
                "(SELECT id FROM jobs WHERE status = ?)",
                ("running",),
            )
            return cur.rowcount

    def list_leases(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM leases ORDER BY acquired_at ASC"
            ).fetchall()
            return [self._row_to_lease(r) for r in rows]

    def upsert_run_index(self, entry: Dict[str, Any]) -> None:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs_index ("
                "run_id, dedup_key, source, local_path, gcs_prefix, host, "
                "started_at, gbench_commit, models_json, tags_json, "
                "benchmark_mode, summary_json, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "dedup_key = excluded.dedup_key, "
                "source = excluded.source, "
                "local_path = COALESCE(excluded.local_path, "
                "runs_index.local_path), "
                "gcs_prefix = COALESCE(excluded.gcs_prefix, "
                "runs_index.gcs_prefix), "
                "host = COALESCE(excluded.host, runs_index.host), "
                "started_at = COALESCE(excluded.started_at, "
                "runs_index.started_at), "
                "gbench_commit = COALESCE(excluded.gbench_commit, "
                "runs_index.gbench_commit), "
                "models_json = excluded.models_json, "
                "tags_json = excluded.tags_json, "
                "benchmark_mode = COALESCE(excluded.benchmark_mode, "
                "runs_index.benchmark_mode), "
                "summary_json = COALESCE(excluded.summary_json, "
                "runs_index.summary_json), "
                "updated_at = excluded.updated_at",
                (
                    entry["run_id"],
                    entry.get("dedup_key"),
                    entry.get("source", "local"),
                    entry.get("local_path"),
                    entry.get("gcs_prefix"),
                    entry.get("host"),
                    entry.get("started_at"),
                    entry.get("gbench_commit"),
                    json.dumps(entry.get("models") or []),
                    json.dumps(entry.get("tags") or []),
                    entry.get("benchmark_mode"),
                    json.dumps(entry.get("summary"))
                    if entry.get("summary") is not None
                    else None,
                    now,
                ),
            )

    def list_runs_index(self, limit: int = 500) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs_index ORDER BY started_at DESC, "
                "updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [
                {
                    "run_id": r["run_id"],
                    "dedup_key": r["dedup_key"],
                    "source": r["source"],
                    "local_path": r["local_path"],
                    "gcs_prefix": r["gcs_prefix"],
                    "host": r["host"],
                    "started_at": r["started_at"],
                    "gbench_commit": r["gbench_commit"],
                    "models": json.loads(r["models_json"]),
                    "tags": json.loads(r["tags_json"]),
                    "benchmark_mode": r["benchmark_mode"],
                    "summary": (
                        json.loads(r["summary_json"])
                        if r["summary_json"]
                        else None
                    ),
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]
