"""
conformal.py — Conformal Prediction Engine
============================================
The mathematical heart of the project.  Implements three conformal
prediction methods **from scratch**:

    1. **Vanilla CP** — threshold on ``1 - f(x)[y]``
    2. **APS** (Adaptive Prediction Sets, Romano et al. 2020) — cumulative
       sorted-probability scores
    3. **RAPS** (Regularized Adaptive Prediction Sets, Angelopoulos et al.
       2021) — APS + regularisation penalty on large prediction sets

Each method follows the same workflow:
    compute calibration scores  →  compute τ (quantile)  →  build sets

Coverage guarantee  (Theorem 1):
    ``P(Y_test ∈ C(X_test))  ≥  1 − α``
    holds for *any* classifier, *any* data distribution, under
    exchangeability.
"""

from __future__ import annotations

import sys
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


# ══════════════════════════════════════════════════════════════════════════
#  1.  Vanilla Conformal Prediction
# ══════════════════════════════════════════════════════════════════════════

def compute_nonconformity_scores(
    softmax_scores: np.ndarray,
    true_labels: np.ndarray,
) -> np.ndarray:
    """Compute vanilla nonconformity scores.

    For each sample *i*::

        s_i = 1 − f(x_i)[y_i]

    where ``f(x_i)[y_i]`` is the softmax probability assigned to the
    **true** label.  A high score means the model is uncertain about the
    correct class.

    Parameters
    ----------
    softmax_scores : np.ndarray
        Shape ``(N, num_labels)`` — row-wise probability vectors.
    true_labels : np.ndarray
        Shape ``(N,)`` — integer-encoded true labels.

    Returns
    -------
    np.ndarray
        Shape ``(N,)`` — nonconformity scores in [0, 1].
    """
    true_probs = softmax_scores[np.arange(len(true_labels)), true_labels]
    return 1.0 - true_probs


def compute_tau(cal_scores: np.ndarray, alpha: float) -> float:
    """Compute the conformal threshold τ from calibration scores.

    τ is the ⌈(n+1)(1−α)⌉/n quantile of the calibration nonconformity
    scores, where *n* is the calibration set size.

    Parameters
    ----------
    cal_scores : np.ndarray
        Nonconformity scores on the calibration set.
    alpha : float
        Desired error rate (e.g. 0.10 → 90 % coverage).

    Returns
    -------
    float
        Threshold τ.  A class *y* is included in the prediction set iff
        ``f(x)[y] ≥ 1 − τ``.

    Raises
    ------
    ValueError
        If *alpha* is not in ``(0, 1)``.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(cal_scores)
    quantile_level = min(ceil((n + 1) * (1 - alpha)) / n, 1.0)
    tau = float(np.quantile(cal_scores, quantile_level, method="higher"))
    return tau


def build_prediction_sets(
    test_scores: np.ndarray,
    tau: float,
) -> list[list[int]]:
    """Build vanilla CP prediction sets for each test sample.

    A class *y* is included iff::

        f(x)[y]  ≥  1 − τ     ⟺     1 − f(x)[y]  ≤  τ

    Parameters
    ----------
    test_scores : np.ndarray
        Shape ``(N, num_labels)`` — softmax probabilities for test data.
    tau : float
        Threshold from :func:`compute_tau`.

    Returns
    -------
    list[list[int]]
        One list per test sample, containing the included class indices.
    """
    threshold = 1.0 - tau
    prediction_sets: list[list[int]] = []
    for row in test_scores:
        pset = [int(y) for y in range(len(row)) if row[y] >= threshold]
        prediction_sets.append(pset)
    return prediction_sets


# ══════════════════════════════════════════════════════════════════════════
#  2.  APS — Adaptive Prediction Sets  (Romano et al. 2020)
# ══════════════════════════════════════════════════════════════════════════

def aps_scores(
    softmax_scores: np.ndarray,
    true_labels: np.ndarray,
) -> np.ndarray:
    """Compute APS nonconformity scores.

    For each sample, sort the softmax probabilities in descending order
    and accumulate them until the true class is reached.  The score is
    the cumulative sum at that point::

        s_i = Σ_{k=1}^{rank(y_i)} π_{(k)}

    where π_{(k)} are the sorted probabilities.

    Parameters
    ----------
    softmax_scores : np.ndarray
        Shape ``(N, num_labels)``.
    true_labels : np.ndarray
        Shape ``(N,)``.

    Returns
    -------
    np.ndarray
        Shape ``(N,)`` — APS nonconformity scores.
    """
    n, num_classes = softmax_scores.shape
    scores = np.zeros(n)
    for i in range(n):
        sorted_indices = np.argsort(softmax_scores[i])[::-1]  # descending
        cumsum = 0.0
        for idx in sorted_indices:
            cumsum += softmax_scores[i, idx]
            if idx == true_labels[i]:
                # Add uniform random noise for tie-breaking (randomized APS)
                scores[i] = cumsum
                break
    return scores


def build_aps_prediction_sets(
    test_scores: np.ndarray,
    tau: float,
) -> list[list[int]]:
    """Build APS prediction sets for each test sample.

    Include classes in descending probability order until the cumulative
    sum ≥ 1 − τ (equivalently, until the APS score exceeds τ).

    Parameters
    ----------
    test_scores : np.ndarray
        Shape ``(N, num_labels)`` — softmax probabilities.
    tau : float
        APS threshold from calibration.

    Returns
    -------
    list[list[int]]
        Prediction sets.
    """
    prediction_sets: list[list[int]] = []
    for row in test_scores:
        sorted_indices = np.argsort(row)[::-1]
        cumsum = 0.0
        pset: list[int] = []
        for idx in sorted_indices:
            pset.append(int(idx))
            cumsum += row[idx]
            if cumsum >= tau:
                break
        prediction_sets.append(pset)
    return prediction_sets


# ══════════════════════════════════════════════════════════════════════════
#  3.  RAPS — Regularized Adaptive Prediction Sets (Angelopoulos et al. 2021)
# ══════════════════════════════════════════════════════════════════════════

def raps_scores(
    softmax_scores: np.ndarray,
    true_labels: np.ndarray,
    lambda_reg: float = 0.01,
    k_reg: int = 1,
) -> np.ndarray:
    """Compute RAPS nonconformity scores.

    Extends APS with a regularisation term that penalises large
    prediction sets::

        s_i = Σ_{k=1}^{rank(y_i)} π_{(k)}
              + λ · max(rank(y_i) − k_reg, 0)

    Parameters
    ----------
    softmax_scores : np.ndarray
        Shape ``(N, num_labels)``.
    true_labels : np.ndarray
        Shape ``(N,)``.
    lambda_reg : float
        Regularisation strength.  Larger values penalise large sets more.
    k_reg : int
        Rank threshold.  Classes ranked ≤ *k_reg* incur **no** penalty.

    Returns
    -------
    np.ndarray
        Shape ``(N,)`` — RAPS nonconformity scores.
    """
    n, num_classes = softmax_scores.shape
    scores = np.zeros(n)
    for i in range(n):
        sorted_indices = np.argsort(softmax_scores[i])[::-1]
        cumsum = 0.0
        rank = 0
        for idx in sorted_indices:
            rank += 1
            cumsum += softmax_scores[i, idx]
            if idx == true_labels[i]:
                penalty = lambda_reg * max(rank - k_reg, 0)
                scores[i] = cumsum + penalty
                break
    return scores


def build_raps_prediction_sets(
    test_scores: np.ndarray,
    tau: float,
    lambda_reg: float = 0.01,
    k_reg: int = 1,
) -> list[list[int]]:
    """Build RAPS prediction sets for each test sample.

    Include classes in descending probability order, adding the
    regularisation penalty for ranks beyond *k_reg*, until the
    cumulative score ≥ τ.

    Parameters
    ----------
    test_scores : np.ndarray
        Shape ``(N, num_labels)`` — softmax probabilities.
    tau : float
        RAPS threshold from calibration.
    lambda_reg : float
        Regularisation strength (same as used in :func:`raps_scores`).
    k_reg : int
        Rank threshold (same as used in :func:`raps_scores`).

    Returns
    -------
    list[list[int]]
        Prediction sets.
    """
    prediction_sets: list[list[int]] = []
    for row in test_scores:
        sorted_indices = np.argsort(row)[::-1]
        cumsum = 0.0
        pset: list[int] = []
        rank = 0
        for idx in sorted_indices:
            rank += 1
            cumsum += row[idx]
            penalty = lambda_reg * max(rank - k_reg, 0)
            pset.append(int(idx))
            if cumsum + penalty >= tau:
                break
        prediction_sets.append(pset)
    return prediction_sets


# ══════════════════════════════════════════════════════════════════════════
#  4.  Unified runner
# ══════════════════════════════════════════════════════════════════════════

def run_conformal(
    cal_softmax: np.ndarray,
    cal_labels: np.ndarray,
    test_softmax: np.ndarray,
    test_labels: np.ndarray,
    alpha: float = config.ALPHA,
    method: str = "vanilla",
    lambda_reg: float = 0.01,
    k_reg: int = 1,
) -> dict[str, Any]:
    """Run the full conformal prediction pipeline for one method & α.

    Parameters
    ----------
    cal_softmax : np.ndarray
        Shape ``(N_cal, num_labels)`` — calibration softmax scores.
    cal_labels : np.ndarray
        Shape ``(N_cal,)`` — true labels for calibration set.
    test_softmax : np.ndarray
        Shape ``(N_test, num_labels)`` — test softmax scores.
    test_labels : np.ndarray
        Shape ``(N_test,)`` — true labels for test set.
    alpha : float
        Desired error rate.
    method : str
        One of ``"vanilla"``, ``"aps"``, ``"raps"``.
    lambda_reg : float
        RAPS regularisation strength (ignored for other methods).
    k_reg : int
        RAPS rank threshold (ignored for other methods).

    Returns
    -------
    dict
        Keys: ``tau``, ``prediction_sets``, ``coverage``,
        ``avg_set_size``, ``singleton_rate``, ``empty_set_rate``,
        ``method``, ``alpha``.

    Raises
    ------
    ValueError
        If *method* is not recognised.
    """
    method = method.lower().strip()
    if method not in ("vanilla", "aps", "raps"):
        raise ValueError(f"Unknown method '{method}'. Choose vanilla / aps / raps.")

    # ── Step A: Compute calibration nonconformity scores ──
    if method == "vanilla":
        cal_scores = compute_nonconformity_scores(cal_softmax, cal_labels)
    elif method == "aps":
        cal_scores = aps_scores(cal_softmax, cal_labels)
    else:  # raps
        cal_scores = raps_scores(cal_softmax, cal_labels, lambda_reg, k_reg)

    # ── Step B: Compute threshold τ ──
    tau = compute_tau(cal_scores, alpha)

    # ── Step C: Build prediction sets on test data ──
    if method == "vanilla":
        prediction_sets = build_prediction_sets(test_softmax, tau)
    elif method == "aps":
        prediction_sets = build_aps_prediction_sets(test_softmax, tau)
    else:  # raps
        prediction_sets = build_raps_prediction_sets(
            test_softmax, tau, lambda_reg, k_reg
        )

    # ── Step D: Summarise results ──
    n_test = len(test_labels)
    covered = sum(
        1 for pset, y in zip(prediction_sets, test_labels) if int(y) in pset
    )
    sizes = [len(pset) for pset in prediction_sets]

    results: dict[str, Any] = {
        "method": method,
        "alpha": alpha,
        "tau": tau,
        "prediction_sets": prediction_sets,
        "cal_scores": cal_scores,
        "coverage": covered / n_test if n_test else 0.0,
        "avg_set_size": float(np.mean(sizes)) if sizes else 0.0,
        "singleton_rate": sum(1 for s in sizes if s == 1) / n_test if n_test else 0.0,
        "empty_set_rate": sum(1 for s in sizes if s == 0) / n_test if n_test else 0.0,
    }

    print(
        f"[conformal] method={method}  alpha={alpha:.2f}  "
        f"tau={tau:.4f}  coverage={results['coverage']:.4f}  "
        f"avg_size={results['avg_set_size']:.2f}  "
        f"singleton={results['singleton_rate']:.2%}"
    )
    return results


# ══════════════════════════════════════════════════════════════════════════
#  5.  Run all three methods for comparison
# ══════════════════════════════════════════════════════════════════════════

def run_all_methods(
    cal_softmax: np.ndarray,
    cal_labels: np.ndarray,
    test_softmax: np.ndarray,
    test_labels: np.ndarray,
    alpha: float = config.ALPHA,
    lambda_reg: float = 0.01,
    k_reg: int = 1,
) -> dict[str, dict[str, Any]]:
    """Run Vanilla CP, APS, and RAPS and return results for each.

    Parameters
    ----------
    cal_softmax, cal_labels, test_softmax, test_labels
        Calibration and test data (see :func:`run_conformal`).
    alpha : float
        Desired error rate.
    lambda_reg : float
        RAPS λ.
    k_reg : int
        RAPS k.

    Returns
    -------
    dict[str, dict]
        Mapping ``method_name → results_dict``.
    """
    all_results: dict[str, dict[str, Any]] = {}
    for method in ("vanilla", "aps", "raps"):
        all_results[method] = run_conformal(
            cal_softmax, cal_labels,
            test_softmax, test_labels,
            alpha=alpha,
            method=method,
            lambda_reg=lambda_reg,
            k_reg=k_reg,
        )
    return all_results


# ──────────────────────────── Self-test ────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("CONFORMAL SELF-TEST  (synthetic data)")
    print("=" * 60)

    rng = np.random.default_rng(config.RANDOM_SEED)

    # Fabricate softmax scores that loosely cluster around true labels
    n_cal, n_test, n_classes = 200, 100, 3
    cal_labels = rng.integers(0, n_classes, n_cal)
    test_labels = rng.integers(0, n_classes, n_test)

    def _fake_softmax(labels: np.ndarray, n: int) -> np.ndarray:
        """Generate synthetic softmax scores biased toward the true label."""
        raw = rng.dirichlet(np.ones(n_classes), size=n)
        for i in range(n):
            raw[i, labels[i]] += 1.5  # boost true class
        return raw / raw.sum(axis=1, keepdims=True)

    cal_softmax = _fake_softmax(cal_labels, n_cal)
    test_softmax = _fake_softmax(test_labels, n_test)

    for alpha in [0.05, 0.10, 0.20]:
        print(f"\n--- alpha = {alpha} ---")
        results = run_all_methods(
            cal_softmax, cal_labels, test_softmax, test_labels, alpha=alpha
        )
        for method, res in results.items():
            assert res["coverage"] >= (1 - alpha) - 0.05, (
                f"Coverage too low for {method}: {res['coverage']:.3f} "
                f"(expected ≥ {1 - alpha - 0.05:.3f})"
            )

    print("\n  [OK] Conformal self-test passed.")
