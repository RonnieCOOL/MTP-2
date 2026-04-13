"""
visualize.py — Publication-Quality Figures for MTP2 Report
===========================================================
Generates all six figures used in the thesis:

    Fig 1 — Nonconformity score distribution (calibration)
    Fig 2 — Coverage vs α curve (key result)
    Fig 3 — Prediction set size distribution
    Fig 4 — Reliability diagram (calibration quality)
    Fig 5 — Risk tier breakdown with prediction-set overlay
    Fig 6 — Efficiency tradeoff curve (coverage vs set size)

Every figure is DPI-300, serif font, clean spines — ready for LaTeX.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# ─────────────────── Global style ──────────────────────────────────────────
_STYLE_APPLIED = False


def _apply_style() -> None:
    """Apply publication-quality matplotlib defaults (idempotent)."""
    global _STYLE_APPLIED
    if _STYLE_APPLIED:
        return
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.figsize": (8, 5),
    })
    sns.set_palette("deep")
    _STYLE_APPLIED = True


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 1 — Nonconformity Score Distribution
# ═══════════════════════════════════════════════════════════════════════════

def plot_nonconformity_distribution(
    cal_scores: np.ndarray,
    tau: float,
    alpha: float,
    save_path: str,
) -> None:
    """Histogram of calibration nonconformity scores with τ line.

    Parameters
    ----------
    cal_scores : np.ndarray
        Shape ``(N_cal,)`` — nonconformity scores.
    tau : float
        Conformal threshold.
    alpha : float
        Desired error rate (shown in title).
    save_path : str
        Output image path (e.g. ``"outputs/figures/fig1_calibration.png"``).
    """
    _apply_style()
    fig, ax = plt.subplots()

    ax.hist(cal_scores, bins=50, density=True, alpha=0.7,
            color="#4C72B0", edgecolor="white", linewidth=0.5,
            label="Calibration scores")
    ax.axvline(x=tau, color="#C44E52", linestyle="--", linewidth=2,
               label=f"τ = {tau:.3f}")

    below_tau = (cal_scores <= tau).mean()
    ax.set_xlabel("Nonconformity Score  (1 − f(x)[y])")
    ax.set_ylabel("Density")
    ax.set_title(f"Calibration Score Distribution  (α = {alpha:.2f})")
    ax.legend(loc="upper right")
    ax.annotate(f"{below_tau:.1%} below τ",
                xy=(tau, 0), xytext=(tau + 0.05, ax.get_ylim()[1] * 0.6),
                arrowprops=dict(arrowstyle="->", color="#C44E52"),
                fontsize=10, color="#C44E52")

    _save_and_close(fig, save_path)


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 2 — Coverage vs Alpha
# ═══════════════════════════════════════════════════════════════════════════

def plot_coverage_vs_alpha(
    results_df: pd.DataFrame,
    save_path: str,
) -> None:
    """Plot empirical coverage against α, overlaid with theoretical line.

    Parameters
    ----------
    results_df : pd.DataFrame
        Must have columns ``alpha``, ``coverage``, and optionally ``method``.
    save_path : str
        Output image path.
    """
    _apply_style()
    fig, ax = plt.subplots()

    # Theoretical guarantee: 1 - α
    alphas_smooth = np.linspace(0.01, 0.35, 100)
    ax.plot(alphas_smooth, 1 - alphas_smooth, "k--", linewidth=1.5,
            label="Theoretical (1 − α)", alpha=0.6)

    # Empirical curves per method
    if "method" in results_df.columns:
        methods = results_df["method"].unique()
    else:
        methods = ["vanilla"]
        results_df = results_df.assign(method="vanilla")

    markers = {"vanilla": "o", "aps": "s", "raps": "D"}
    colors = {"vanilla": "#4C72B0", "aps": "#55A868", "raps": "#C44E52"}
    for method in methods:
        subset = results_df[results_df["method"] == method].sort_values("alpha")
        ax.plot(subset["alpha"], subset["coverage"],
                marker=markers.get(method, "o"),
                color=colors.get(method, "#4C72B0"),
                linewidth=2, markersize=7,
                label=f"{method.upper()} (empirical)")

    ax.set_xlabel("α  (desired error rate)")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Coverage vs α — Conformal Guarantee Verification")
    ax.set_xlim(0.0, 0.35)
    ax.set_ylim(0.6, 1.02)
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    _save_and_close(fig, save_path)


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 3 — Prediction Set Size Distribution
# ═══════════════════════════════════════════════════════════════════════════

def plot_set_size_distribution(
    prediction_sets: list[list[int]] | dict[str, list[list[int]]],
    save_path: str,
) -> None:
    """Bar chart of prediction-set sizes (optionally grouped by method).

    Parameters
    ----------
    prediction_sets : list or dict
        Either a flat list of prediction sets **or** a dict mapping
        ``method_name → list of prediction sets`` for grouped bars.
    save_path : str
        Output image path.
    """
    _apply_style()
    fig, ax = plt.subplots()

    if isinstance(prediction_sets, dict):
        # Grouped bar chart
        methods = list(prediction_sets.keys())
        size_labels = [1, 2, 3]
        x = np.arange(len(size_labels))
        width = 0.25
        colors = {"vanilla": "#4C72B0", "aps": "#55A868", "raps": "#C44E52"}

        for i, method in enumerate(methods):
            sizes = [len(p) for p in prediction_sets[method]]
            counts = [sizes.count(s) / len(sizes) * 100 for s in size_labels]
            ax.bar(x + i * width, counts, width,
                   label=method.upper(), color=colors.get(method, None),
                   edgecolor="white", linewidth=0.5)

        ax.set_xticks(x + width)
        ax.set_xticklabels(["Singleton (1)", "Pair (2)", "Full (3)"])
    else:
        # Single method
        sizes = [len(p) for p in prediction_sets]
        size_labels = sorted(set(sizes))
        counts = [sizes.count(s) / len(sizes) * 100 for s in size_labels]
        ax.bar(size_labels, counts, color="#4C72B0", edgecolor="white",
               linewidth=0.5, label="Prediction sets")
        ax.set_xticks(size_labels)
        ax.set_xticklabels([f"Size {s}" for s in size_labels])

    ax.set_xlabel("Prediction Set Size")
    ax.set_ylabel("Percentage of Test Samples (%)")
    ax.set_title("Prediction Set Size Distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    _save_and_close(fig, save_path)


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 4 — Reliability Diagram
# ═══════════════════════════════════════════════════════════════════════════

def plot_reliability_diagram(
    softmax_scores: np.ndarray,
    true_labels: np.ndarray,
    save_path: str,
    n_bins: int = 10,
) -> None:
    """Reliability (calibration) diagram with ECE annotation.

    Parameters
    ----------
    softmax_scores : np.ndarray
        Shape ``(N, num_labels)``.
    true_labels : np.ndarray
        Shape ``(N,)``.
    save_path : str
        Output image path.
    n_bins : int
        Number of bins for the calibration curve.
    """
    _apply_style()
    fig, ax = plt.subplots()

    # One-vs-rest: use max-confidence and correct/incorrect
    confidences = np.max(softmax_scores, axis=1)
    predictions = np.argmax(softmax_scores, axis=1)
    accuracies = (predictions == true_labels).astype(int)

    try:
        fraction_pos, mean_pred = calibration_curve(
            accuracies, confidences, n_bins=n_bins, strategy="uniform"
        )
    except ValueError:
        # Fallback if bins are empty
        fraction_pos, mean_pred = calibration_curve(
            accuracies, confidences, n_bins=5, strategy="quantile"
        )

    # Perfect calibration diagonal
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, alpha=0.6,
            label="Perfect calibration")

    # Actual calibration
    ax.plot(mean_pred, fraction_pos, "o-", color="#4C72B0",
            linewidth=2, markersize=7, label="Model")

    # Fill gap (miscalibration area)
    ax.fill_between(mean_pred, fraction_pos, mean_pred,
                    alpha=0.15, color="#C44E52", label="Miscalibration gap")

    # ECE annotation
    from src.evaluate import expected_calibration_error  # noqa: avoid circular at module level
    ece = expected_calibration_error(softmax_scores, true_labels, n_bins)
    ax.annotate(f"ECE = {ece:.4f}", xy=(0.6, 0.15),
                fontsize=12, color="#C44E52",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#C44E52"))

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Accuracy")
    ax.set_title("Reliability Diagram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")

    _save_and_close(fig, save_path)


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 5 — Risk Tier Breakdown
# ═══════════════════════════════════════════════════════════════════════════

def plot_risk_tier_breakdown(
    prediction_sets: list[list[int]],
    true_labels: np.ndarray,
    save_path: str,
) -> None:
    """Stacked bar chart: set sizes per true risk tier.

    Parameters
    ----------
    prediction_sets : list[list[int]]
        One list per test sample.
    true_labels : np.ndarray
        Shape ``(N,)``.
    save_path : str
        Output image path.
    """
    _apply_style()
    fig, ax = plt.subplots()

    tiers = ["LOW", "MEDIUM", "HIGH"]
    tier_ints = [config.TIER_TO_INT[t] for t in tiers]
    size_categories = ["Singleton (1)", "Pair (2)", "Full (3)"]
    colors = ["#55A868", "#DDAA33", "#C44E52"]

    fractions: dict[str, list[float]] = {cat: [] for cat in size_categories}

    for t_int in tier_ints:
        mask = true_labels == t_int
        tier_sizes = [len(prediction_sets[i]) for i in range(len(mask)) if mask[i]]
        n_tier = len(tier_sizes)
        if n_tier == 0:
            for cat in size_categories:
                fractions[cat].append(0.0)
            continue
        fractions["Singleton (1)"].append(tier_sizes.count(1) / n_tier)
        fractions["Pair (2)"].append(tier_sizes.count(2) / n_tier)
        fractions["Full (3)"].append(tier_sizes.count(3) / n_tier)

    x = np.arange(len(tiers))
    bottom = np.zeros(len(tiers))
    for cat, color in zip(size_categories, colors):
        vals = fractions[cat]
        ax.bar(x, vals, bottom=bottom, label=cat, color=color,
               edgecolor="white", linewidth=0.5)
        bottom += np.array(vals)

    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_xlabel("True Risk Tier")
    ax.set_ylabel("Fraction of Samples")
    ax.set_title("Prediction Set Size by Risk Tier")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    _save_and_close(fig, save_path)


# ═══════════════════════════════════════════════════════════════════════════
#  Figure 6 — Efficiency Tradeoff Curve
# ═══════════════════════════════════════════════════════════════════════════

def plot_efficiency_tradeoff(
    efficiency_df: pd.DataFrame,
    save_path: str,
) -> None:
    """Coverage vs average set size, one curve per method.

    Parameters
    ----------
    efficiency_df : pd.DataFrame
        Columns: ``alpha``, ``coverage``, ``avg_set_size``, ``method``.
    save_path : str
        Output image path.
    """
    _apply_style()
    fig, ax = plt.subplots()

    methods = efficiency_df["method"].unique() if "method" in efficiency_df.columns else ["vanilla"]
    markers = {"vanilla": "o", "aps": "s", "raps": "D"}
    colors = {"vanilla": "#4C72B0", "aps": "#55A868", "raps": "#C44E52"}

    for method in methods:
        subset = efficiency_df[efficiency_df["method"] == method].sort_values("alpha")
        ax.plot(subset["avg_set_size"], subset["coverage"],
                marker=markers.get(method, "o"),
                color=colors.get(method, "#4C72B0"),
                linewidth=2, markersize=8,
                label=method.upper())

        # Annotate individual alpha values
        for _, row in subset.iterrows():
            ax.annotate(
                f"α={row['alpha']:.2f}",
                xy=(row["avg_set_size"], row["coverage"]),
                textcoords="offset points", xytext=(8, 5),
                fontsize=8, alpha=0.8,
            )

    ax.set_xlabel("Average Prediction Set Size")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Efficiency–Coverage Tradeoff")
    ax.set_xlim(0.8, 3.2)
    ax.set_ylim(0.65, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)

    _save_and_close(fig, save_path)


# ═══════════════════════════════════════════════════════════════════════════
#  Master figure generator
# ═══════════════════════════════════════════════════════════════════════════

def generate_all_figures(
    results: dict[str, dict[str, Any]],
    test_softmax: np.ndarray,
    test_labels: np.ndarray,
    cal_softmax: np.ndarray,
    cal_labels: np.ndarray,
    figures_dir: str = config.FIGURES_DIR,
    alpha_values: list[float] = config.ALPHA_VALUES,
) -> None:
    """Generate all six figures and save to *figures_dir*.

    Parameters
    ----------
    results : dict[str, dict]
        Mapping ``method_name → conformal results dict``.
    test_softmax : np.ndarray
        Test-set softmax scores.
    test_labels : np.ndarray
        True labels for the test set.
    cal_softmax : np.ndarray
        Calibration-set softmax scores.
    cal_labels : np.ndarray
        True labels for the calibration set.
    figures_dir : str
        Output directory.
    alpha_values : list[float]
        α values used in the sweep.
    """
    os.makedirs(figures_dir, exist_ok=True)

    # Pick the first available method for single-method plots
    primary = list(results.values())[0]

    # ── Fig 1: Nonconformity distribution ──
    plot_nonconformity_distribution(
        primary["cal_scores"], primary["tau"], primary["alpha"],
        os.path.join(figures_dir, "fig1_calibration.png"),
    )

    # ── Fig 2: Coverage vs α ──
    from src.evaluate import efficiency_curve as eff_curve  # noqa
    frames: list[pd.DataFrame] = []
    for method_name in results:
        ef = eff_curve(
            cal_softmax, cal_labels, test_softmax, test_labels,
            alpha_values=alpha_values, method=method_name,
        )
        frames.append(ef)
    coverage_df = pd.concat(frames, ignore_index=True)
    plot_coverage_vs_alpha(coverage_df, os.path.join(figures_dir, "fig2_coverage.png"))

    # ── Fig 3: Set size distribution (grouped by method) ──
    set_dict = {m: r["prediction_sets"] for m, r in results.items()}
    plot_set_size_distribution(set_dict, os.path.join(figures_dir, "fig3_set_sizes.png"))

    # ── Fig 4: Reliability diagram ──
    plot_reliability_diagram(
        test_softmax, test_labels,
        os.path.join(figures_dir, "fig4_reliability.png"),
    )

    # ── Fig 5: Risk tier breakdown (use primary method) ──
    plot_risk_tier_breakdown(
        primary["prediction_sets"], test_labels,
        os.path.join(figures_dir, "fig5_risk_distribution.png"),
    )

    # ── Fig 6: Efficiency tradeoff ──
    plot_efficiency_tradeoff(
        coverage_df, os.path.join(figures_dir, "fig6_efficiency_tradeoff.png"),
    )

    print(f"[visualize] All 6 figures saved to {figures_dir}")


# ═══════════════════════════════════════════════════════════════════════════
#  Helper
# ═══════════════════════════════════════════════════════════════════════════

def _save_and_close(fig: plt.Figure, path: str) -> None:
    """Save a figure to disk and close it to free memory.

    Parameters
    ----------
    fig : plt.Figure
        Matplotlib figure.
    path : str
        Output file path.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved -> {path}")


# ──────────────────────────── Self-test ────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("VISUALIZE SELF-TEST  (synthetic data)")
    print("=" * 60)

    rng = np.random.default_rng(config.RANDOM_SEED)
    n, k = 300, 3
    labels = rng.integers(0, k, n)
    raw = rng.dirichlet(np.ones(k), size=n)
    for i in range(n):
        raw[i, labels[i]] += 1.5
    softmax = raw / raw.sum(axis=1, keepdims=True)

    cal_scores = 1 - softmax[np.arange(n), labels]
    tau = float(np.quantile(cal_scores, 0.90))

    # Fake prediction sets
    psets: list[list[int]] = []
    for i in range(n):
        p = [int(labels[i])]
        if rng.random() < 0.3:
            p.append(int((labels[i] + 1) % k))
        psets.append(p)

    out = "outputs/figures/_selftest"
    os.makedirs(out, exist_ok=True)

    plot_nonconformity_distribution(cal_scores, tau, 0.10,
                                    os.path.join(out, "fig1.png"))
    plot_reliability_diagram(softmax, labels, os.path.join(out, "fig4.png"))
    plot_risk_tier_breakdown(psets, labels, os.path.join(out, "fig5.png"))
    plot_set_size_distribution(psets, os.path.join(out, "fig3.png"))

    # Coverage vs alpha (minimal)
    df = pd.DataFrame({
        "alpha": [0.05, 0.10, 0.15, 0.20],
        "coverage": [0.97, 0.93, 0.88, 0.82],
        "avg_set_size": [2.5, 2.1, 1.7, 1.3],
        "method": "vanilla",
    })
    plot_coverage_vs_alpha(df, os.path.join(out, "fig2.png"))
    plot_efficiency_tradeoff(df, os.path.join(out, "fig6.png"))

    print("  [OK] Visualize self-test passed.  Check outputs/figures/_selftest/")
