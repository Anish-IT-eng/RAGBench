from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def summarize_distribution(values: Sequence[float]) -> dict[str, float]:
    """Return summary statistics (n, mean, std, median, p95, min, max)."""
    if not values:
        return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": std,
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def bootstrap_confidence_interval(
    values: Sequence[float],
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute deterministic paired-query bootstrap CI: (mean, ci_low, ci_high).

    Assumes `values` is a sample of per-query metrics from a fixed corpus;
    CI reflects query-sampling uncertainty within that dataset, not cross-domain generalization.
    """
    if not values:
        return 0.0, 0.0, 0.0
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return mean_val, low, high


def paired_comparison(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two configurations paired on the exact same query set (B minus A).

    Uses a seeded paired bootstrap CI for mean difference and a two-sided
    paired sign-flip permutation test for p-value.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(f"Paired arrays must have equal length ({len(scores_a)} != {len(scores_b)}).")
    if not scores_a:
        return {
            "n": 0,
            "mean_a": 0.0,
            "mean_b": 0.0,
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "wins_b": 0,
            "wins_a": 0,
            "ties": 0,
        }

    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diffs = b - a
    mean_diff, ci_low, ci_high = bootstrap_confidence_interval(
        diffs.tolist(), confidence=0.95, n_resamples=n_resamples, seed=seed
    )

    if np.allclose(diffs, 0.0):
        p_value = 1.0
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(diffs)))
        perm_means = np.mean(diffs * signs, axis=1)
        p_value = float((np.sum(np.abs(perm_means) >= abs(mean_diff)) + 1) / (n_resamples + 1))

    return {
        "n": int(len(diffs)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "wins_b": int(np.sum(diffs > 1e-12)),
        "wins_a": int(np.sum(diffs < -1e-12)),
        "ties": int(np.sum(np.abs(diffs) <= 1e-12)),
        "assumption": "Paired observations on a fixed query set; does not imply universal superiority.",
    }
