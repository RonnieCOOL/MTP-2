"""
evaluate.py — Evaluation Metrics for Conformal Prediction
==========================================================
Computes every metric reported in the results chapter:

    • Empirical coverage (must be ≥ 1 − α)
    • Average prediction-set size (smaller ⇒ more informative)
    • Conditional coverage per risk tier (fairness check)
    • Expected Calibration Error (ECE)
    • Singleton / null / full-set rates
    • Efficiency curve (coverage vs. set size across α sweep)
    • Baseline argmax accuracy for comparison

All results are serialised to JSON for reproducibility.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.conformal import run_conformal  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════
#  Core metrics
# ═══════════════════════════════════════════════════════════════════════════

def empirical_coverage(
    prediction_sets: list[list[int]],
    true_labels: np.ndarray,
) -> float:
    """Fraction of test samples whose true label is in the prediction set.

    Parameters
    ----------
    prediction_sets : list[list[int]]
        One list per test sample.
    true_labels : np.ndarray
        Shape ``(N,)``.

    Returns
    -------
    float
        Empirical coverage in [0, 1].
    """
    n = len(true_labels)
    if n == 0:
        return 0.0
    covered = sum(
        1 for pset, y in zip(prediction_sets, true_labels) if int(y) in pset
    )
    return covered / n


def avg_set_size(prediction_sets: list[list[int]]) -> float:
    """Mean cardinality of the prediction sets.

    Parameters
    ----------
    prediction_sets : list[list[int]]
        One list per test sample.

    Returns
    -------
    float
        Average size.  Best possible = 1.0.
    """
    if not prediction_sets:
        return 0.0
    return float(np.mean([len(pset) for pset in prediction_sets]))


def conditional_coverage(
    prediction_sets: list[list[int]],
    true_labels: np.ndarray,
    n_classes: int = config.NUM_LABELS,
) -> dict[str, float]:
    """Per-class coverage (fairness / conditional validity check).

    Parameters
    ----------
    prediction_sets : list[list[int]]
        One list per test sample.
    true_labels : np.ndarray
        Shape ``(N,)``.
    n_classes : int
        Number of classes.

    Returns
    -------
    dict[str, float]
        Maps ``"class_<i>"`` → coverage for that class.
    """
    cov: dict[str, float] = {}
    for c in range(n_classes):
        mask = true_labels == c
        if mask.sum() == 0:
            cov[f"class_{c}"] = float("nan")
            continue
        covered = sum(
            1
            for pset, y, m in zip(prediction_sets, true_labels, mask)
            if m and int(y) in pset
        )
        cov[f"class_{c}"] = covered / mask.sum()
    # Also add tier names for readability
    for c in range(n_classes):
        tier_name = config.INT_TO_TIER.get(c, f"class_{c}")
        cov[tier_name] = cov[f"class_{c}"]
    return cov


# ═══════════════════════════════════════════════════════════════════════════
#  Calibration metric
# ═══════════════════════════════════════════════════════════════════════════

def expected_calibration_error(
    softmax_scores: np.ndarray,
    true_labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE).

    Bins predictions by confidence and measures the gap between
    predicted confidence and observed accuracy::

        ECE = Σ_b  (|B_b| / N) · |avg_confidence_b − avg_accuracy_b|

    Parameters
    ----------
    softmax_scores : np.ndarray
        Shape ``(N, num_labels)``.
    true_labels : np.ndarray
        Shape ``(N,)``.
    n_bins : int
        Number of equal-width bins on [0, 1].

    Returns
    -------
    float
        ECE value (lower is better; 0 = perfectly calibrated).
    """
    confidences = np.max(softmax_scores, axis=1)
    predictions = np.argmax(softmax_scores, axis=1)
    accuracies = (predictions == true_labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(true_labels)

    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confidences > lo) & (confidences <= hi)
        prop = in_bin.sum() / n_total
        if in_bin.sum() == 0:
            continue
        avg_conf = confidences[in_bin].mean()
        avg_acc = accuracies[in_bin].mean()
        ece += prop * abs(avg_conf - avg_acc)

    return float(ece)


# ═══════════════════════════════════════════════════════════════════════════
#  Set-size statistics
# ═══════════════════════════════════════════════════════════════════════════

def set_size_stats(prediction_sets: list[list[int]]) -> dict[str, float]:
    """Compute singleton, null, and full-set rates.

    Parameters
    ----------
    prediction_sets : list[list[int]]
        One list per test sample.

    Returns
    -------
    dict[str, float]
        ``singleton_rate``, ``null_rate``, ``full_set_rate``.
    """
    n = len(prediction_sets)
    if n == 0:
        return {"singleton_rate": 0.0, "null_rate": 0.0, "full_set_rate": 0.0}
    sizes = [len(p) for p in prediction_sets]
    return {
        "singleton_rate": sum(1 for s in sizes if s == 1) / n,
        "null_rate": sum(1 for s in sizes if s == 0) / n,
        "full_set_rate": sum(1 for s in sizes if s == config.NUM_LABELS) / n,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Baseline comparison
# ═══════════════════════════════════════════════════════════════════════════

def argmax_accuracy(
    softmax_scores: np.ndarray,
    true_labels: np.ndarray,
) -> float:
    """Accuracy of the naïve argmax classifier (no conformal wrapper).

    Parameters
    ----------
    softmax_scores : np.ndarray
        Shape ``(N, num_labels)``.
    true_labels : np.ndarray
        Shape ``(N,)``.

    Returns
    -------
    float
        Fraction of correct predictions.
    """
    preds = np.argmax(softmax_scores, axis=1)
    return float(np.mean(preds == true_labels))


# ═══════════════════════════════════════════════════════════════════════════
#  Efficiency curve (alpha sweep)
# ═══════════════════════════════════════════════════════════════════════════

def efficiency_curve(
    cal_softmax: np.ndarray,
    cal_labels: np.ndarray,
    test_softmax: np.ndarray,
    test_labels: np.ndarray,
    alpha_values: list[float] = config.ALPHA_VALUES,
    method: str = "vanilla",
    lambda_reg: float = 0.01,
    k_reg: int = 1,
) -> pd.DataFrame:
    """Sweep over α values and record (coverage, avg_set_size) pairs.

    Parameters
    ----------
    cal_softmax, cal_labels, test_softmax, test_labels
        Calibration and test data.
    alpha_values : list[float]
        α values to sweep.
    method : str
        ``"vanilla"``, ``"aps"``, or ``"raps"``.
    lambda_reg, k_reg : float, int
        RAPS hyper-parameters (ignored for other methods).

    Returns
    -------
    pd.DataFrame
        Columns: ``alpha``, ``coverage``, ``avg_set_size``, ``method``.
    """
    rows: list[dict[str, Any]] = []
    for alpha in sorted(alpha_values):
        res = run_conformal(
            cal_softmax, cal_labels,
            test_softmax, test_labels,
            alpha=alpha,
            method=method,
            lambda_reg=lambda_reg,
            k_reg=k_reg,
        )
        rows.append({
            "alpha": alpha,
            "coverage": res["coverage"],
            "avg_set_size": res["avg_set_size"],
            "method": method,
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
#  Master evaluation function
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_all(
    conformal_results: dict[str, Any],
    test_softmax: np.ndarray,
    test_labels: np.ndarray,
    cal_softmax: np.ndarray,
    cal_labels: np.ndarray,
    alpha_values: list[float] = config.ALPHA_VALUES,
) -> dict[str, Any]:
    """Compute every metric and bundle into a single dictionary.

    Parameters
    ----------
    conformal_results : dict
        Output of :func:`~src.conformal.run_conformal` (any method).
    test_softmax : np.ndarray
        Test-set softmax scores.
    test_labels : np.ndarray
        True labels for the test set.
    cal_softmax : np.ndarray
        Calibration-set softmax scores.
    cal_labels : np.ndarray
        True labels for the calibration set.
    alpha_values : list[float]
        For the efficiency curve.

    Returns
    -------
    dict[str, Any]
        All metrics in a JSON-serialisable structure.
    """
    psets = conformal_results["prediction_sets"]
    method = conformal_results.get("method", "vanilla")

    metrics: dict[str, Any] = {
        "method": method,
        "alpha": conformal_results["alpha"],
        "tau": conformal_results["tau"],
        "empirical_coverage": empirical_coverage(psets, test_labels),
        "avg_set_size": avg_set_size(psets),
        "conditional_coverage": conditional_coverage(psets, test_labels),
        "ece": expected_calibration_error(test_softmax, test_labels),
        **set_size_stats(psets),
        "baseline_argmax_accuracy": argmax_accuracy(test_softmax, test_labels),
    }

    # Efficiency curve for this method
    eff_df = efficiency_curve(
        cal_softmax, cal_labels, test_softmax, test_labels,
        alpha_values=alpha_values, method=method,
    )
    metrics["efficiency_curve"] = eff_df.to_dict(orient="records")

    return metrics


# ═══════════════════════════════════════════════════════════════════════════
#  Save / Load
# ═══════════════════════════════════════════════════════════════════════════

def save_metrics(metrics: dict[str, Any], path: str = config.METRICS_PATH) -> None:
    """Serialise metrics to a JSON file.

    Parameters
    ----------
    metrics : dict
        Output of :func:`evaluate_all`.
    path : str
        Destination JSON file path.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Convert numpy types for JSON serialisation
    def _convert(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(x) for x in obj]
        return obj

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_convert(metrics), fh, indent=2)
    print(f"[evaluate] Saved metrics -> {path}")


def load_metrics(path: str = config.METRICS_PATH) -> dict[str, Any]:
    """Load metrics from a JSON file.

    Parameters
    ----------
    path : str
        Path to the saved JSON.

    Returns
    -------
    dict[str, Any]
        Previously saved metrics.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Metrics file not found at '{path}'.")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ──────────────────────────── Self-test ────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("EVALUATE SELF-TEST  (synthetic data)")
    print("=" * 60)

    rng = np.random.default_rng(config.RANDOM_SEED)

    n_test, n_classes = 200, 3
    test_labels = rng.integers(0, n_classes, n_test)
    # Fake softmax scores biased toward true label
    raw = rng.dirichlet(np.ones(n_classes), size=n_test)
    for i in range(n_test):
        raw[i, test_labels[i]] += 1.5
    test_softmax = raw / raw.sum(axis=1, keepdims=True)

    # Fake prediction sets (include true label ~90 % of the time)
    prediction_sets: list[list[int]] = []
    for i in range(n_test):
        if rng.random() < 0.92:
            pset = [int(test_labels[i])]
            if rng.random() < 0.3:
                pset.append(int((test_labels[i] + 1) % n_classes))
        else:
            pset = [int((test_labels[i] + 1) % n_classes)]
        prediction_sets.append(pset)

    cov = empirical_coverage(prediction_sets, test_labels)
    avg_sz = avg_set_size(prediction_sets)
    cond_cov = conditional_coverage(prediction_sets, test_labels)
    ece = expected_calibration_error(test_softmax, test_labels)
    ss = set_size_stats(prediction_sets)
    acc = argmax_accuracy(test_softmax, test_labels)

    print(f"  Coverage         : {cov:.4f}")
    print(f"  Avg set size     : {avg_sz:.4f}")
    print(f"  Conditional cov  : {cond_cov}")
    print(f"  ECE              : {ece:.4f}")
    print(f"  Set-size stats   : {ss}")
    print(f"  Argmax accuracy  : {acc:.4f}")

    # Save / reload round-trip
    test_path = "outputs/results/_selftest_metrics.json"
    save_metrics({"coverage": cov, "ece": ece}, test_path)
    reloaded = load_metrics(test_path)
    assert abs(reloaded["coverage"] - cov) < 1e-9
    os.remove(test_path)

    print("  [OK] Evaluate self-test passed.")
