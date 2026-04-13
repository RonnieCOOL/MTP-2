"""
main.py — End-to-End Pipeline for Conformal Prediction Legal NLP
=================================================================
Orchestrates the full pipeline::

    1. Load config
    2. data_loader  → load CUAD, clean, split → train/cal/test CSVs
    3. model        → fine-tune LegalBERT on train.csv (NEW)
    4. model        → compute softmax scores → scores.npy
    5. conformal    → compute τ, build prediction sets (Vanilla + APS + RAPS)
    6. evaluate     → compute all metrics → metrics.json
    7. visualize    → generate 6 publication-quality figures
    8. Print summary table to console

Usage examples::

    python main.py --alpha 0.10 --method raps
    python main.py --sweep
    python main.py --figures-only
    python main.py --skip-finetune --skip-model
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

import config
from src.conformal import run_all_methods, run_conformal
from src.data_loader import run_data_pipeline
from src.evaluate import evaluate_all, save_metrics, efficiency_curve
from src.model import (
    fine_tune_model,
    get_softmax_scores,
    has_finetuned_checkpoint,
    load_finetuned_model,
    load_model,
    load_scores,
    save_finetuned_model,
    save_scores,
)
from src.visualize import generate_all_figures


# ══════════════════════════════════════════════════════════════════════════
#  Argument parser
# ══════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the pipeline.

    Returns
    -------
    argparse.Namespace
        Parsed arguments with attributes: ``alpha``, ``method``, ``data``,
        ``sweep``, ``figures_only``, ``skip_model``, ``skip_finetune``.
    """
    parser = argparse.ArgumentParser(
        description="Conformal Prediction for Legal NLP Risk Scoring (MTP-2)"
    )
    parser.add_argument(
        "--alpha", type=float, default=config.ALPHA,
        help=f"Desired error rate (default: {config.ALPHA})"
    )
    parser.add_argument(
        "--method", type=str, default="vanilla",
        choices=["vanilla", "aps", "raps"],
        help="Conformal method to use (default: vanilla)"
    )
    parser.add_argument(
        "--data", type=str, default=config.DATA_PATH,
        help=f"Path to CUAD_v1.json (default: {config.DATA_PATH})"
    )
    parser.add_argument(
        "--sweep", action="store_true",
        help="Run all alpha values and all three methods"
    )
    parser.add_argument(
        "--figures-only", action="store_true",
        help="Regenerate figures from saved scores and results"
    )
    parser.add_argument(
        "--skip-model", action="store_true",
        help="Skip model inference; load pre-computed scores from disk"
    )
    parser.add_argument(
        "--skip-finetune", action="store_true",
        help="Skip fine-tuning; use existing checkpoint or base model"
    )
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════
#  Pipeline helpers
# ══════════════════════════════════════════════════════════════════════════

def _load_split_labels(split_csv: str) -> np.ndarray:
    """Read a processed CSV and return the integer labels as an ndarray.

    Parameters
    ----------
    split_csv : str
        Path to a CSV with ``label_int`` column.

    Returns
    -------
    np.ndarray
        Integer labels, shape ``(N,)``.
    """
    df = pd.read_csv(split_csv)
    return df["label_int"].values


def _load_split_texts(split_csv: str) -> list[str]:
    """Read a processed CSV and return clause texts.

    Parameters
    ----------
    split_csv : str
        Path to a CSV with ``clause_text`` column.

    Returns
    -------
    list[str]
        List of clause text strings.
    """
    df = pd.read_csv(split_csv)
    return df["clause_text"].tolist()


def _invalidate_cached_scores() -> None:
    """Delete stale softmax score files so they get recomputed.

    Called after fine-tuning produces a new model checkpoint, since the
    old scores were computed from a different (un-trained) model.
    """
    cal_scores_path = config.SCORES_PATH.replace(
        "softmax_scores", "softmax_scores_cal")
    test_scores_path = config.SCORES_PATH.replace(
        "softmax_scores", "softmax_scores_test")
    for p in (cal_scores_path, test_scores_path):
        if os.path.isfile(p):
            os.remove(p)
            print(f"[main] Removed stale scores: {p}")


def _print_summary(all_results: dict[str, dict[str, Any]]) -> None:
    """Print a compact summary table to the console.

    Parameters
    ----------
    all_results : dict
        Mapping ``method_name → results_dict``.
    """
    print("\n" + "=" * 72)
    print(f"{'Method':<10} {'Alpha':>6} {'Tau':>8} {'Coverage':>10} "
          f"{'Avg Size':>10} {'Singleton':>10} {'Empty':>8}")
    print("-" * 72)
    for method, res in all_results.items():
        print(
            f"{method.upper():<10} {res['alpha']:>6.2f} {res['tau']:>8.4f} "
            f"{res['coverage']:>10.4f} {res['avg_set_size']:>10.2f} "
            f"{res['singleton_rate']:>10.2%} {res['empty_set_rate']:>8.2%}"
        )
    print("=" * 72)


# ══════════════════════════════════════════════════════════════════════════
#  Main pipeline
# ══════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Execute the complete conformal prediction pipeline."""
    args = parse_args()
    t0 = time.time()

    print("=" * 62)
    print("  Conformal Prediction for Legal NLP Risk Scoring -- MTP-2")
    print("=" * 62 + "\n")

    train_csv = os.path.join(config.PROCESSED_DIR, "train.csv")
    cal_csv = os.path.join(config.PROCESSED_DIR, "calibration.csv")
    test_csv = os.path.join(config.PROCESSED_DIR, "test.csv")

    # ── Step 1 & 2: Data loading ──────────────────────────────────────────
    if not args.figures_only:
        if not os.path.isfile(cal_csv):
            print("[main] Running data pipeline ...")
            run_data_pipeline(json_path=args.data)
        else:
            print("[main] Processed CSVs found; skipping data pipeline.")

    # ── Step 3: Fine-tune LegalBERT ───────────────────────────────────────
    cal_scores_path = config.SCORES_PATH.replace(
        "softmax_scores", "softmax_scores_cal")
    test_scores_path = config.SCORES_PATH.replace(
        "softmax_scores", "softmax_scores_test")

    if not args.figures_only and not args.skip_model:
        if has_finetuned_checkpoint() and not args.skip_finetune:
            # Checkpoint exists — load it directly
            print("[main] Fine-tuned checkpoint found; loading ...")
            model, tokenizer = load_finetuned_model()
        elif not args.skip_finetune:
            # No checkpoint — fine-tune from scratch
            print("[main] No fine-tuned checkpoint found; starting training ...")
            model, tokenizer = load_model()

            train_texts = _load_split_texts(train_csv)
            train_labels = _load_split_labels(train_csv)

            # Use calibration set for per-epoch validation
            val_texts = _load_split_texts(cal_csv)
            val_labels = _load_split_labels(cal_csv)

            model = fine_tune_model(
                train_texts, train_labels,
                model, tokenizer,
                val_texts=val_texts,
                val_labels=val_labels,
            )

            save_finetuned_model(model, tokenizer)

            # Invalidate old scores — they were from the un-trained model
            _invalidate_cached_scores()
        else:
            # --skip-finetune: use base (un-trained) model
            print("[main] Skipping fine-tuning (--skip-finetune).")
            if has_finetuned_checkpoint():
                model, tokenizer = load_finetuned_model()
            else:
                model, tokenizer = load_model()

    # ── Step 4: Model inference ───────────────────────────────────────────
    if not args.figures_only and not args.skip_model:
        if not (os.path.isfile(cal_scores_path) and os.path.isfile(test_scores_path)):
            print("[main] Computing softmax scores ...")

            cal_texts = _load_split_texts(cal_csv)
            test_texts = _load_split_texts(test_csv)

            cal_softmax = get_softmax_scores(cal_texts, model, tokenizer)
            test_softmax = get_softmax_scores(test_texts, model, tokenizer)

            save_scores(cal_softmax, cal_scores_path)
            save_scores(test_softmax, test_scores_path)

            # Free GPU memory
            del model
            if config.DEVICE == "cuda":
                import torch
                torch.cuda.empty_cache()
        else:
            print("[main] Pre-computed scores found; loading from disk.")
            cal_softmax = load_scores(cal_scores_path)
            test_softmax = load_scores(test_scores_path)
    else:
        print("[main] Loading pre-computed scores from disk ...")
        cal_softmax = load_scores(cal_scores_path)
        test_softmax = load_scores(test_scores_path)

    cal_labels = _load_split_labels(cal_csv)
    test_labels = _load_split_labels(test_csv)

    # ── Step 5: Conformal prediction ──────────────────────────────────────
    print("\n[main] Running conformal prediction ...")
    if args.sweep:
        # Full sweep: all methods × all alphas
        all_results: dict[str, dict[str, Any]] = run_all_methods(
            cal_softmax, cal_labels, test_softmax, test_labels,
            alpha=args.alpha,
        )
    else:
        # Single method
        res = run_conformal(
            cal_softmax, cal_labels, test_softmax, test_labels,
            alpha=args.alpha, method=args.method,
        )
        all_results = {args.method: res}

    # ── Step 6: Evaluation ────────────────────────────────────────────────
    print("\n[main] Evaluating ...")
    primary_method = list(all_results.keys())[0]
    metrics = evaluate_all(
        all_results[primary_method],
        test_softmax, test_labels,
        cal_softmax, cal_labels,
        alpha_values=config.ALPHA_VALUES,
    )
    save_metrics(metrics, config.METRICS_PATH)

    # ── Step 7: Figures ───────────────────────────────────────────────────
    print("\n[main] Generating figures ...")
    generate_all_figures(
        all_results,
        test_softmax, test_labels,
        cal_softmax, cal_labels,
        figures_dir=config.FIGURES_DIR,
        alpha_values=config.ALPHA_VALUES,
    )

    # ── Step 8: Summary ───────────────────────────────────────────────────
    _print_summary(all_results)

    elapsed = time.time() - t0
    print(f"\n[main] Pipeline completed in {elapsed:.1f}s")
    print(f"[main] Metrics   -> {config.METRICS_PATH}")
    print(f"[main] Figures   -> {config.FIGURES_DIR}")


# ──────────────────────────── Entry point ──────────────────────────────────
if __name__ == "__main__":
    main()
