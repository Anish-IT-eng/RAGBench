from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import uuid

from ragbench.storage.sqlite import SQLiteStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class RegressionThresholds:
    """Configurable thresholds for classifying retrieval & performance changes."""

    quality_regression_pct: float = 2.0
    quality_warning_pct: float = 0.5
    quality_zero_base_abs: float = 0.02
    latency_regression_pct: float = 20.0
    latency_warning_pct: float = 10.0
    index_size_regression_pct: float = 50.0
    index_size_warning_pct: float = 25.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MetricDelta:
    """Comparison of a single aggregate metric between baseline and candidate."""

    metric_name: str
    display_name: str
    higher_is_better: bool
    baseline_value: float | None
    candidate_value: float | None
    abs_delta: float | None
    pct_change: float | None
    classification: str  # Improved | Unchanged | Warning | Regression | Inconclusive

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CompatibilityResult:
    """Validation result confirming whether two runs can be fairly compared."""

    compatible: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dataset_id: str | None = None
    dataset_fingerprint: str | None = None
    top_k: int | None = None
    evaluation_mode: str = "evaluated"
    common_query_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compatible": self.compatible,
            "issues": list(self.issues),
            "warnings": list(self.warnings),
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "top_k": self.top_k,
            "evaluation_mode": self.evaluation_mode,
            "common_query_count": len(self.common_query_ids),
        }


@dataclass(slots=True)
class QueryRegressionItem:
    """Per-question comparison between baseline and candidate retrieval."""

    query_id: str
    status: str  # Improved | Degraded | Unchanged
    baseline_mrr: float | None
    candidate_mrr: float | None
    mrr_delta: float | None
    baseline_recall: float | None
    candidate_recall: float | None
    recall_delta: float | None
    baseline_ndcg: float | None
    candidate_ndcg: float | None
    ndcg_delta: float | None
    baseline_latency_ms: float
    candidate_latency_ms: float
    latency_delta_ms: float
    newly_retrieved_relevant: list[str] = field(default_factory=list)
    lost_relevant: list[str] = field(default_factory=list)
    rank_changes: dict[str, dict[str, int | None]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RegressionReport:
    """Complete experiment regression analysis report."""

    comparison_id: str
    baseline_run_id: str
    candidate_run_id: str
    created_at: str
    overall_classification: str  # Improved | Warning | Regression | Inconclusive
    summary_reason: str
    compatibility: CompatibilityResult
    thresholds: RegressionThresholds
    metric_deltas: list[MetricDelta] = field(default_factory=list)
    query_comparisons: list[QueryRegressionItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "created_at": self.created_at,
            "overall_classification": self.overall_classification,
            "summary_reason": self.summary_reason,
            "compatibility": self.compatibility.to_dict(),
            "thresholds": self.thresholds.to_dict(),
            "metric_deltas": [m.to_dict() for m in self.metric_deltas],
            "query_comparisons": [q.to_dict() for q in self.query_comparisons],
        }


def _safe_pct_change(baseline: float, candidate: float) -> float | None:
    if baseline == 0.0:
        return None
    return ((candidate - baseline) / abs(baseline)) * 100.0


def _classify_quality_metric(
    baseline: float | None,
    candidate: float | None,
    thresholds: RegressionThresholds,
) -> tuple[float | None, float | None, str]:
    if baseline is None or candidate is None:
        return None, None, "Inconclusive"
    abs_delta = candidate - baseline
    pct = _safe_pct_change(baseline, candidate)

    if abs_delta == 0.0:
        return 0.0, 0.0 if pct is not None else None, "Unchanged"

    if baseline == 0.0:
        if abs_delta >= thresholds.quality_zero_base_abs:
            return abs_delta, None, "Improved"
        if abs_delta <= -thresholds.quality_zero_base_abs:
            return abs_delta, None, "Regression"
        return abs_delta, None, "Unchanged"

    assert pct is not None
    if pct <= -thresholds.quality_regression_pct:
        return abs_delta, pct, "Regression"
    if pct <= -thresholds.quality_warning_pct:
        return abs_delta, pct, "Warning"
    if pct >= thresholds.quality_warning_pct:
        return abs_delta, pct, "Improved"
    return abs_delta, pct, "Unchanged"


def _classify_cost_metric(
    baseline: float | None,
    candidate: float | None,
    warning_pct: float,
    regression_pct: float,
) -> tuple[float | None, float | None, str]:
    if baseline is None or candidate is None:
        return None, None, "Inconclusive"
    abs_delta = candidate - baseline
    pct = _safe_pct_change(baseline, candidate)
    if abs_delta == 0.0:
        return 0.0, 0.0 if pct is not None else None, "Unchanged"
    if pct is None:
        return abs_delta, None, "Warning" if abs_delta > 0 else "Improved"
    if pct >= regression_pct:
        return abs_delta, pct, "Regression"
    if pct >= warning_pct:
        return abs_delta, pct, "Warning"
    if pct <= -warning_pct:
        return abs_delta, pct, "Improved"
    return abs_delta, pct, "Unchanged"


def validate_experiment_compatibility(
    store: SQLiteStore,
    baseline_exp: dict[str, Any] | None,
    candidate_exp: dict[str, Any] | None,
    baseline_qrs: list[dict[str, Any]],
    candidate_qrs: list[dict[str, Any]],
) -> CompatibilityResult:
    """Verify two experiments share dataset fingerprint, evaluation mode, top_k, and queries."""
    issues: list[str] = []
    warnings: list[str] = []

    if baseline_exp is None:
        issues.append("Baseline experiment not found in SQLite store.")
    if candidate_exp is None:
        issues.append("Candidate experiment not found in SQLite store.")
    if issues:
        return CompatibilityResult(compatible=False, issues=issues)

    assert baseline_exp is not None and candidate_exp is not None

    if baseline_exp.get("status") != "completed":
        issues.append(f"Baseline run '{baseline_exp['run_id']}' status is '{baseline_exp.get('status')}', expected 'completed'.")
    if candidate_exp.get("status") != "completed":
        issues.append(f"Candidate run '{candidate_exp['run_id']}' status is '{candidate_exp.get('status')}', expected 'completed'.")

    b_ds_id = baseline_exp.get("dataset_id")
    c_ds_id = candidate_exp.get("dataset_id")
    b_ds = store.get_dataset(b_ds_id) if b_ds_id else None
    c_ds = store.get_dataset(c_ds_id) if c_ds_id else None
    b_fp = (b_ds or {}).get("fingerprint")
    c_fp = (c_ds or {}).get("fingerprint")

    if b_ds_id != c_ds_id:
        issues.append(f"Dataset mismatch: baseline='{b_ds_id}' vs candidate='{c_ds_id}'.")
    elif b_fp and c_fp and b_fp != c_fp:
        issues.append(f"Dataset fingerprint mismatch: '{b_fp[:12]}' vs '{c_fp[:12]}'.")

    b_cfg = baseline_exp.get("full_config") or {}
    c_cfg = candidate_exp.get("full_config") or {}
    b_k = int(b_cfg.get("top_k", 10))
    c_k = int(c_cfg.get("top_k", 10))
    if b_k != c_k:
        issues.append(f"Top-K mismatch: baseline top_k={b_k} vs candidate top_k={c_k}.")

    b_mode = (baseline_exp.get("resource_info") or {}).get("evaluation_mode", "evaluated")
    c_mode = (candidate_exp.get("resource_info") or {}).get("evaluation_mode", "evaluated")
    if b_mode != c_mode:
        issues.append(f"Evaluation mode mismatch: baseline='{b_mode}' vs candidate='{c_mode}'.")

    b_qids = {r["query_id"] for r in baseline_qrs}
    c_qids = {r["query_id"] for r in candidate_qrs}
    common_qids = sorted(b_qids & c_qids)
    if not common_qids:
        issues.append("No overlapping query results found between baseline and candidate.")
    elif b_qids != c_qids:
        warnings.append(
            f"Query sets differ slightly ({len(common_qids)} common of {len(b_qids)} baseline / {len(c_qids)} candidate)."
        )

    if b_mode == "retrieval_only" and not issues:
        warnings.append("Both runs are in Retrieval-Only Mode (no gold qrels); quality regression is inconclusive.")

    return CompatibilityResult(
        compatible=(len(issues) == 0),
        issues=issues,
        warnings=warnings,
        dataset_id=b_ds_id,
        dataset_fingerprint=b_fp or c_fp,
        top_k=b_k,
        evaluation_mode=b_mode,
        common_query_ids=common_qids,
    )


def _analyze_query_regressions(
    common_qids: list[str],
    b_map: dict[str, dict[str, Any]],
    c_map: dict[str, dict[str, Any]],
    k: int,
    eval_mode: str,
) -> list[QueryRegressionItem]:
    recall_key = f"recall_at_{k}"
    ndcg_key = f"ndcg_at_{k}"
    items: list[QueryRegressionItem] = []

    for qid in common_qids:
        br = b_map[qid]
        cr = c_map[qid]
        bm = br.get("metrics") or {}
        cm = cr.get("metrics") or {}

        if eval_mode == "retrieval_only" or ("mrr" not in bm and "mrr" not in cm):
            b_mrr = c_mrr = mrr_d = None
            b_rec = c_rec = rec_d = None
            b_ndcg = c_ndcg = ndcg_d = None
            q_status = "Unchanged"
        else:
            b_mrr = float(bm.get("mrr", 0.0))
            c_mrr = float(cm.get("mrr", 0.0))
            mrr_d = c_mrr - b_mrr

            b_rec = float(bm.get(recall_key, 0.0))
            c_rec = float(cm.get(recall_key, 0.0))
            rec_d = c_rec - b_rec

            b_ndcg = float(bm.get(ndcg_key, 0.0))
            c_ndcg = float(cm.get(ndcg_key, 0.0))
            ndcg_d = c_ndcg - b_ndcg

            if (ndcg_d < -1e-9) or (mrr_d < -1e-9) or (rec_d < -1e-9):
                q_status = "Degraded" if (ndcg_d + mrr_d + rec_d) < -1e-9 else "Unchanged"
                if (ndcg_d > 1e-9 or mrr_d > 1e-9 or rec_d > 1e-9) and (ndcg_d + mrr_d + rec_d) > 1e-9:
                    q_status = "Improved"
            elif (ndcg_d > 1e-9) or (mrr_d > 1e-9) or (rec_d > 1e-9):
                q_status = "Improved"
            else:
                q_status = "Unchanged"

        rel_info = br.get("relevance_info") or cr.get("relevance_info") or {}
        pos_gold = {gid for gid, score in rel_info.items() if float(score) > 0}
        b_ids = list(br.get("retrieved_ids") or [])[:k]
        c_ids = list(cr.get("retrieved_ids") or [])[:k]
        b_set, c_set = set(b_ids), set(c_ids)

        newly_rel = sorted(pos_gold & (c_set - b_set))
        lost_rel = sorted(pos_gold & (b_set - c_set))

        b_ranks = {iid: idx for idx, iid in enumerate(b_ids, start=1)}
        c_ranks = {iid: idx for idx, iid in enumerate(c_ids, start=1)}
        rank_changes: dict[str, dict[str, int | None]] = {}
        for iid in sorted(pos_gold | b_set | c_set):
            rb = b_ranks.get(iid)
            rc = c_ranks.get(iid)
            if rb != rc and (iid in pos_gold or rb is not None or rc is not None):
                if iid in pos_gold:
                    rank_changes[iid] = {"baseline_rank": rb, "candidate_rank": rc}

        b_lat = float(br.get("latency_ms", 0.0))
        c_lat = float(cr.get("latency_ms", 0.0))
        items.append(
            QueryRegressionItem(
                query_id=qid,
                status=q_status,
                baseline_mrr=b_mrr,
                candidate_mrr=c_mrr,
                mrr_delta=mrr_d,
                baseline_recall=b_rec,
                candidate_recall=c_rec,
                recall_delta=rec_d,
                baseline_ndcg=b_ndcg,
                candidate_ndcg=c_ndcg,
                ndcg_delta=ndcg_d,
                baseline_latency_ms=b_lat,
                candidate_latency_ms=c_lat,
                latency_delta_ms=c_lat - b_lat,
                newly_retrieved_relevant=newly_rel,
                lost_relevant=lost_rel,
                rank_changes=rank_changes,
            )
        )
    return items


def compare_experiments_for_regression(
    store: SQLiteStore,
    baseline_run_id: str,
    candidate_run_id: str,
    thresholds: RegressionThresholds | None = None,
    comparison_id: str | None = None,
) -> RegressionReport:
    """Compare a baseline run against a candidate run and classify regressions."""
    eff_thresholds = thresholds or RegressionThresholds()
    eff_id = comparison_id or f"cmp_{uuid.uuid4().hex[:12]}"
    created_at = _utc_now_iso()

    baseline_exp = store.get_experiment(baseline_run_id)
    candidate_exp = store.get_experiment(candidate_run_id)
    baseline_qrs = store.get_query_results(baseline_run_id) if baseline_exp else []
    candidate_qrs = store.get_query_results(candidate_run_id) if candidate_exp else []

    # Attach resource_info from run_summaries if not present on get_experiment()
    if baseline_exp is not None:
        b_sum = store.get_run_summary(baseline_run_id) or {}
        baseline_exp["aggregate_metrics"] = b_sum.get("aggregate_metrics")
        baseline_exp["resource_info"] = b_sum.get("resource_info")
        baseline_exp["index_size_bytes"] = b_sum.get("index_size_bytes")
    if candidate_exp is not None:
        c_sum = store.get_run_summary(candidate_run_id) or {}
        candidate_exp["aggregate_metrics"] = c_sum.get("aggregate_metrics")
        candidate_exp["resource_info"] = c_sum.get("resource_info")
        candidate_exp["index_size_bytes"] = c_sum.get("index_size_bytes")

    compat = validate_experiment_compatibility(
        store, baseline_exp, candidate_exp, baseline_qrs, candidate_qrs
    )
    if not compat.compatible:
        return RegressionReport(
            comparison_id=eff_id,
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            created_at=created_at,
            overall_classification="Inconclusive",
            summary_reason="; ".join(compat.issues),
            compatibility=compat,
            thresholds=eff_thresholds,
        )

    assert baseline_exp is not None and candidate_exp is not None
    k = compat.top_k or 10
    b_agg = baseline_exp.get("aggregate_metrics") or {}
    c_agg = candidate_exp.get("aggregate_metrics") or {}

    recall_key, ndcg_key = f"recall_at_{k}", f"ndcg_at_{k}"
    is_ro = compat.evaluation_mode == "retrieval_only"

    deltas: list[MetricDelta] = []
    for key, label in [(recall_key, f"Recall@{k}"), ("mrr", "MRR"), (ndcg_key, f"nDCG@{k}")]:
        bv = None if is_ro else b_agg.get(key)
        cv = None if is_ro else c_agg.get(key)
        bv_f = float(bv) if bv is not None else None
        cv_f = float(cv) if cv is not None else None
        abs_d, pct, cls = _classify_quality_metric(bv_f, cv_f, eff_thresholds)
        deltas.append(
            MetricDelta(
                metric_name=key,
                display_name=label,
                higher_is_better=True,
                baseline_value=bv_f,
                candidate_value=cv_f,
                abs_delta=abs_d,
                pct_change=pct,
                classification=cls,
            )
        )

    b_lat = b_agg.get("mean_latency_ms")
    c_lat = c_agg.get("mean_latency_ms")
    b_lat_f = float(b_lat) if b_lat is not None else None
    c_lat_f = float(c_lat) if c_lat is not None else None
    lat_d, lat_pct, lat_cls = _classify_cost_metric(
        b_lat_f,
        c_lat_f,
        eff_thresholds.latency_warning_pct,
        eff_thresholds.latency_regression_pct,
    )
    deltas.append(
        MetricDelta(
            metric_name="mean_latency_ms",
            display_name="Mean Latency (ms)",
            higher_is_better=False,
            baseline_value=b_lat_f,
            candidate_value=c_lat_f,
            abs_delta=lat_d,
            pct_change=lat_pct,
            classification=lat_cls,
        )
    )

    b_idx = baseline_exp.get("index_size_bytes")
    c_idx = candidate_exp.get("index_size_bytes")
    b_idx_f = float(b_idx) if b_idx is not None else None
    c_idx_f = float(c_idx) if c_idx is not None else None
    idx_d, idx_pct, idx_cls = _classify_cost_metric(
        b_idx_f,
        c_idx_f,
        eff_thresholds.index_size_warning_pct,
        eff_thresholds.index_size_regression_pct,
    )
    deltas.append(
        MetricDelta(
            metric_name="index_size_bytes",
            display_name="Index Size (bytes)",
            higher_is_better=False,
            baseline_value=b_idx_f,
            candidate_value=c_idx_f,
            abs_delta=idx_d,
            pct_change=idx_pct,
            classification=idx_cls,
        )
    )

    b_map = {r["query_id"]: r for r in baseline_qrs}
    c_map = {r["query_id"]: r for r in candidate_qrs}
    query_items = _analyze_query_regressions(
        compat.common_query_ids, b_map, c_map, k=k, eval_mode=compat.evaluation_mode
    )

    classes = {d.classification for d in deltas}
    if "Regression" in classes:
        overall = "Regression"
        reg_names = [d.display_name for d in deltas if d.classification == "Regression"]
        reason = f"Regression detected in: {', '.join(reg_names)}."
    elif "Warning" in classes:
        overall = "Warning"
        warn_names = [d.display_name for d in deltas if d.classification == "Warning"]
        reason = f"Warning threshold exceeded in: {', '.join(warn_names)}."
    elif is_ro:
        overall = "Inconclusive"
        reason = "Retrieval-Only Mode: quality metrics unavailable (no gold qrels)."
    elif "Improved" in classes:
        overall = "Improved"
        imp_names = [d.display_name for d in deltas if d.classification == "Improved"]
        reason = f"Improvements observed in: {', '.join(imp_names)} with no regressions."
    else:
        overall = "Inconclusive"
        reason = "No measurable metric change beyond threshold tolerances."

    return RegressionReport(
        comparison_id=eff_id,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        created_at=created_at,
        overall_classification=overall,
        summary_reason=reason,
        compatibility=compat,
        thresholds=eff_thresholds,
        metric_deltas=deltas,
        query_comparisons=query_items,
    )
