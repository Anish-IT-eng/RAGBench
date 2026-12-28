from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from ragbench.domain.models import DatasetBundle, ExperimentRun, QueryResult


class SQLiteStore:
    """Transactional SQLite persistence for datasets, experiments, and results."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    dataset_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    run_id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    full_config_json TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    software_version TEXT NOT NULL,
                    model_revision TEXT,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    error_message TEXT,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
                );

                CREATE TABLE IF NOT EXISTS query_results (
                    run_id TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    retrieved_ids_json TEXT NOT NULL,
                    retrieved_scores_json TEXT NOT NULL,
                    relevance_info_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    PRIMARY KEY (run_id, query_id),
                    FOREIGN KEY (run_id) REFERENCES experiments(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS run_summaries (
                    run_id TEXT PRIMARY KEY,
                    aggregate_metrics_json TEXT NOT NULL,
                    build_time_s REAL NOT NULL,
                    index_size_bytes INTEGER NOT NULL,
                    resource_info_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES experiments(run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_experiments_dataset ON experiments(dataset_id);
                CREATE INDEX IF NOT EXISTS idx_query_results_run ON query_results(run_id);
                """
            )

    def upsert_dataset(self, bundle: DatasetBundle) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (dataset_id, name, version, fingerprint, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    name = excluded.name,
                    version = excluded.version,
                    fingerprint = excluded.fingerprint,
                    metadata_json = excluded.metadata_json
                """,
                (
                    bundle.dataset_id,
                    bundle.name,
                    bundle.version,
                    bundle.fingerprint,
                    json.dumps(bundle.metadata, sort_keys=True),
                ),
            )

    def create_experiment(self, run: ExperimentRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    run_id, dataset_id, full_config_json, seed, software_version,
                    model_revision, status, started_at, completed_at, error_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.dataset_id,
                    json.dumps(run.configuration.to_dict(), sort_keys=True),
                    run.seed,
                    run.software_version,
                    run.model_revision,
                    run.status,
                    run.started_at,
                    run.completed_at,
                    run.error_message,
                ),
            )

    def complete_experiment(
        self,
        run_id: str,
        status: str,
        completed_at: str,
        query_results: list[QueryResult] | None = None,
        aggregate_metrics: dict[str, float] | None = None,
        build_time_s: float = 0.0,
        index_size_bytes: int = 0,
        resource_info: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE experiments
                SET status = ?, completed_at = ?, error_message = ?
                WHERE run_id = ?
                """,
                (status, completed_at, error_message, run_id),
            )
            if query_results:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO query_results (
                        run_id, query_id, retrieved_ids_json, retrieved_scores_json,
                        relevance_info_json, metrics_json, latency_ms
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            qr.run_id,
                            qr.query_id,
                            json.dumps(qr.retrieved_ids),
                            json.dumps(qr.retrieved_scores),
                            json.dumps(qr.relevance_info),
                            json.dumps(qr.metrics),
                            qr.latency_ms,
                        )
                        for qr in query_results
                    ],
                )
            if aggregate_metrics is not None:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO run_summaries (
                        run_id, aggregate_metrics_json, build_time_s,
                        index_size_bytes, resource_info_json
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        json.dumps(aggregate_metrics, sort_keys=True),
                        build_time_s,
                        index_size_bytes,
                        json.dumps(resource_info or {}, sort_keys=True),
                    ),
                )

    def get_experiment(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["full_config"] = json.loads(result.pop("full_config_json"))
            return result

    def get_run_summary(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM run_summaries WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["aggregate_metrics"] = json.loads(result.pop("aggregate_metrics_json"))
            result["resource_info"] = json.loads(result.pop("resource_info_json"))
            return result

    def get_query_results(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_results WHERE run_id = ? ORDER BY query_id",
                (run_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["retrieved_ids"] = json.loads(item.pop("retrieved_ids_json"))
                item["retrieved_scores"] = json.loads(item.pop("retrieved_scores_json"))
                item["relevance_info"] = json.loads(item.pop("relevance_info_json"))
                item["metrics"] = json.loads(item.pop("metrics_json"))
                out.append(item)
            return out
