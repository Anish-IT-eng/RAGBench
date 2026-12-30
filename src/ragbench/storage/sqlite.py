from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from ragbench.domain.models import DatasetBundle, ExperimentRun, QueryResult


class SQLiteStore:
    """Transactional SQLite persistence for datasets, experiments, and results."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            try:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
            except sqlite3.OperationalError:
                pass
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

                CREATE TABLE IF NOT EXISTS regression_comparisons (
                    comparison_id TEXT PRIMARY KEY,
                    baseline_run_id TEXT NOT NULL,
                    candidate_run_id TEXT NOT NULL,
                    dataset_fingerprint TEXT,
                    metric_changes_json TEXT NOT NULL,
                    thresholds_json TEXT NOT NULL,
                    overall_classification TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_regression_created ON regression_comparisons(created_at DESC);
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(query_results)").fetchall()
            }
            if "details_json" not in cols:
                conn.execute("ALTER TABLE query_results ADD COLUMN details_json TEXT")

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
                        relevance_info_json, metrics_json, latency_ms, details_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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
                            json.dumps(qr.details) if qr.details else None,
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
                raw_details = item.pop("details_json", None)
                item["details"] = json.loads(raw_details) if raw_details else {}
                out.append(item)
            return out

    def mark_stale_running_as_failed(
        self,
        error_message: str = "Interrupted before completion",
        completed_at: str | None = None,
    ) -> int:
        """Mark orphaned 'running' experiments as 'failed' without touching completed/failed rows."""
        from datetime import datetime, timezone

        ts = completed_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE experiments
                SET status = 'failed', completed_at = ?, error_message = ?
                WHERE status = 'running'
                """,
                (ts, error_message),
            )
            return int(cur.rowcount)

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY dataset_id").fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["metadata"] = json.loads(item.pop("metadata_json"))
                out.append(item)
            return out

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
            if row is None:
                return None
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            return item

    def list_experiments(self, dataset_id: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT
                e.*,
                rs.aggregate_metrics_json,
                rs.build_time_s,
                rs.index_size_bytes,
                rs.resource_info_json
            FROM experiments e
            LEFT JOIN run_summaries rs ON e.run_id = rs.run_id
        """
        params: tuple[Any, ...] = ()
        if dataset_id is not None:
            query += " WHERE e.dataset_id = ?"
            params = (dataset_id,)
        query += " ORDER BY e.started_at DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["full_config"] = json.loads(item.pop("full_config_json"))
                agg = item.pop("aggregate_metrics_json", None)
                res = item.pop("resource_info_json", None)
                item["aggregate_metrics"] = json.loads(agg) if agg else None
                item["resource_info"] = json.loads(res) if res else None
                out.append(item)
            return out

    def get_query_result(self, run_id: str, query_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM query_results WHERE run_id = ? AND query_id = ?",
                (run_id, query_id),
            ).fetchone()
            if row is None:
                return None
            item = dict(row)
            item["retrieved_ids"] = json.loads(item.pop("retrieved_ids_json"))
            item["retrieved_scores"] = json.loads(item.pop("retrieved_scores_json"))
            item["relevance_info"] = json.loads(item.pop("relevance_info_json"))
            item["metrics"] = json.loads(item.pop("metrics_json"))
            raw_details = item.pop("details_json", None)
            item["details"] = json.loads(raw_details) if raw_details else {}
            return item

    def save_regression_comparison(self, report_dict: dict[str, Any]) -> None:
        """Persist a regression comparison report without altering existing tables."""
        comp = report_dict.get("compatibility") or {}
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO regression_comparisons (
                    comparison_id, baseline_run_id, candidate_run_id,
                    dataset_fingerprint, metric_changes_json, thresholds_json,
                    overall_classification, report_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_dict["comparison_id"],
                    report_dict["baseline_run_id"],
                    report_dict["candidate_run_id"],
                    comp.get("dataset_fingerprint"),
                    json.dumps(report_dict.get("metric_deltas", []), sort_keys=True),
                    json.dumps(report_dict.get("thresholds", {}), sort_keys=True),
                    report_dict["overall_classification"],
                    json.dumps(report_dict, sort_keys=True),
                    report_dict["created_at"],
                ),
            )

    def get_regression_comparison(self, comparison_id: str) -> dict[str, Any] | None:
        """Retrieve a saved regression comparison report by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM regression_comparisons WHERE comparison_id = ?",
                (comparison_id,),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["report_json"])

    def list_regression_comparisons(self) -> list[dict[str, Any]]:
        """List saved regression comparisons ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT comparison_id, baseline_run_id, candidate_run_id,
                       dataset_fingerprint, overall_classification, created_at
                FROM regression_comparisons
                ORDER BY created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]
