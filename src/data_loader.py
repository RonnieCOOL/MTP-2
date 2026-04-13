"""
data_loader.py — CUAD Dataset Loader & Preprocessor
=====================================================
Loads the CUAD v1 JSON (SQuAD format), extracts clause–label pairs,
maps 41 fine-grained labels to 3 risk tiers (HIGH / MEDIUM / LOW),
cleans text, and produces three stratified CSV splits:

    train.csv        (60 %)
    calibration.csv  (20 %)   ← required for conformal prediction
    test.csv         (20 %)
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

# Allow running as a script (python src/data_loader.py)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


# ────────────────────────── Step 1: Load raw JSON ──────────────────────────

def load_cuad(json_path: str) -> dict[str, Any]:
    """Load a CUAD v1 JSON file (SQuAD format).

    Parameters
    ----------
    json_path : str
        Path to ``CUAD_v1.json``.

    Returns
    -------
    dict
        Parsed JSON with ``"data"`` key containing contract entries.

    Raises
    ------
    FileNotFoundError
        If *json_path* does not exist.
    json.JSONDecodeError
        If the file is not valid JSON.
    """
    if not os.path.isfile(json_path):
        raise FileNotFoundError(
            f"CUAD JSON not found at '{json_path}'.  "
            "Download it from https://www.atticusprojectai.org/cuad "
            "and place it at the configured DATA_PATH."
        )
    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    print(f"[data_loader] Loaded {len(data['data'])} contracts from {json_path}")
    return data


# ────────────────────── Step 2: Extract clause-label pairs ─────────────────

def extract_clause_pairs(raw_data: dict[str, Any]) -> pd.DataFrame:
    """Extract (clause_text, label_41, contract_name) triples.

    Only question–answer pairs with **non-empty** answer spans are kept
    (empty answers mean the clause type is absent from that contract).

    Parameters
    ----------
    raw_data : dict
        Output of :func:`load_cuad`.

    Returns
    -------
    pd.DataFrame
        Columns: ``clause_text``, ``label_41``, ``contract_name``.
    """
    records: list[dict[str, str]] = []
    for contract in raw_data["data"]:
        contract_name = contract.get("title", "unknown")
        for paragraph in contract["paragraphs"]:
            for qa in paragraph["qas"]:
                # Skip if no answer span exists
                if not qa.get("answers"):
                    continue
                clause_text = qa["answers"][0]["text"]
                # Label is embedded in the question, e.g.
                # "Highlight the parts … that are related to 'Termination For Convenience'"
                label_41 = _extract_label_from_question(qa["question"])
                records.append({
                    "clause_text": clause_text,
                    "label_41": label_41,
                    "contract_name": contract_name,
                })
    df = pd.DataFrame(records)
    print(f"[data_loader] Extracted {len(df)} clause-label pairs")
    return df


def _extract_label_from_question(question: str) -> str:
    """Pull the clause-category name from a CUAD question string.

    CUAD questions follow patterns like:
        ``"Highlight the parts … related to 'Non-Compete'."``
        ``"Does the contract contain a Termination For Convenience clause?"``

    We try quoted text first, then fall back to the full question.

    Parameters
    ----------
    question : str
        Raw question string from CUAD JSON.

    Returns
    -------
    str
        Extracted label name (stripped of quotes / punctuation).
    """
    # Try single- or double-quoted label
    match = re.search(r"""['"](.+?)['"]""", question)
    if match:
        return match.group(1).strip()
    # Try "related to <LABEL>" pattern
    match = re.search(r"related to\s+(.+?)[\.\?]", question, re.IGNORECASE)
    if match:
        return match.group(1).strip().strip("'\"")
    # Fallback: use the question text after the last "contain" / "related to"
    for keyword in ("contain a ", "contain an ", "contain "):
        if keyword in question.lower():
            idx = question.lower().index(keyword) + len(keyword)
            label = question[idx:].rstrip("?.! ").strip()
            return label
    # Last resort
    return question.strip("?.! ")


# ────────────────── Step 2b: Assign risk tier ─────────────────────────────

def assign_risk_tier(label_41: str) -> str:
    """Map a fine-grained clause category to HIGH / MEDIUM / LOW risk tier.

    Uses the ``config.LABEL_TO_TIER`` reverse lookup (case-insensitive).
    Labels not listed in the config are assigned to ``"MEDIUM"`` by default
    so the pipeline never drops data silently.

    Parameters
    ----------
    label_41 : str
        Fine-grained CUAD clause label (e.g. ``"Non-Compete"``).

    Returns
    -------
    str
        One of ``"HIGH"``, ``"MEDIUM"``, ``"LOW"``.
    """
    return config.LABEL_TO_TIER.get(label_41.lower().strip(), "MEDIUM")


# ────────────────────────── Step 3: Clean text ─────────────────────────────

def clean_clauses(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and filter extracted clauses.

    Processing steps:
        1. Strip leading / trailing whitespace.
        2. Drop exact-duplicate clause texts.
        3. Remove clauses < 20 tokens (too short to be meaningful).
        4. Remove clauses > 512 tokens (would be heavily truncated).
        5. Map ``label_41`` → risk tier and encode as int.

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`extract_clause_pairs`.

    Returns
    -------
    pd.DataFrame
        Columns: ``clause_text``, ``label_41``, ``contract_name``,
        ``label_name`` (risk tier), ``label_int``.
    """
    before = len(df)

    # 1. Strip whitespace
    df = df.copy()
    df["clause_text"] = df["clause_text"].str.strip()

    # 2. Remove duplicate clause texts
    df = df.drop_duplicates(subset="clause_text").reset_index(drop=True)
    print(f"[data_loader] After dedup: {len(df)}  (removed {before - len(df)})")

    # 3–4. Token-length filtering (approximate: split on whitespace)
    token_counts = df["clause_text"].str.split().str.len()
    mask = (token_counts >= 20) & (token_counts <= 512)
    removed = (~mask).sum()
    df = df.loc[mask].reset_index(drop=True)
    print(f"[data_loader] After length filter: {len(df)}  (removed {removed})")

    # 5. Assign risk tier + integer encoding
    df["label_name"] = df["label_41"].apply(assign_risk_tier)
    df["label_int"] = df["label_name"].map(config.TIER_TO_INT)

    # Report class distribution
    print("[data_loader] Class distribution:")
    for tier, count in df["label_name"].value_counts().items():
        print(f"    {tier}: {count}  ({100 * count / len(df):.1f} %)")

    return df


# ─────────────────── Step 4: Train / Calibration / Test split ──────────────

def split_dataset(
    df: pd.DataFrame,
    train_r: float = config.TRAIN_RATIO,
    cal_r: float = config.CALIBRATION_RATIO,
    test_r: float = config.TEST_RATIO,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified three-way split: train / calibration / test.

    Conformal prediction **requires** a held-out calibration set that is
    never seen during training.  The calibration set is used to compute
    the nonconformity threshold (τ).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned clause DataFrame with ``label_int`` column.
    train_r, cal_r, test_r : float
        Proportions that must sum to 1.0.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        ``(train_df, cal_df, test_df)``

    Raises
    ------
    ValueError
        If split ratios do not sum to 1.0 (within tolerance).
    """
    if abs(train_r + cal_r + test_r - 1.0) > 1e-9:
        raise ValueError(
            f"Split ratios must sum to 1.0, got "
            f"{train_r} + {cal_r} + {test_r} = {train_r + cal_r + test_r}"
        )

    # First split: train vs (calibration + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=cal_r + test_r,
        random_state=seed,
        stratify=df["label_int"],
    )

    # Second split: calibration vs test (relative proportion)
    relative_test = test_r / (cal_r + test_r)
    cal_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_df["label_int"],
    )

    print(
        f"[data_loader] Split sizes — "
        f"train: {len(train_df)}, calibration: {len(cal_df)}, test: {len(test_df)}"
    )
    return (
        train_df.reset_index(drop=True),
        cal_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


# ──────────────────────── Step 5: Save to CSV ──────────────────────────────

def save_splits(
    train: pd.DataFrame,
    cal: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: str = config.PROCESSED_DIR,
) -> None:
    """Persist the three splits as CSV files.

    Creates the output directory if it does not exist.

    Parameters
    ----------
    train, cal, test : pd.DataFrame
        DataFrames produced by :func:`split_dataset`.
    output_dir : str
        Directory where ``train.csv``, ``calibration.csv``, ``test.csv``
        will be written.
    """
    os.makedirs(output_dir, exist_ok=True)
    cols = ["clause_text", "label_int", "label_name", "contract_name"]
    train[cols].to_csv(os.path.join(output_dir, "train.csv"), index=False)
    cal[cols].to_csv(os.path.join(output_dir, "calibration.csv"), index=False)
    test[cols].to_csv(os.path.join(output_dir, "test.csv"), index=False)
    print(f"[data_loader] Saved splits to {output_dir}")


# ──────────────────── Convenience: full pipeline in one call ───────────────

def run_data_pipeline(
    json_path: str = config.DATA_PATH,
    output_dir: str = config.PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the full data-loading pipeline.

    Parameters
    ----------
    json_path : str
        Path to ``CUAD_v1.json``.
    output_dir : str
        Directory for processed CSVs.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        ``(train_df, cal_df, test_df)``
    """
    raw = load_cuad(json_path)
    df = extract_clause_pairs(raw)
    df = clean_clauses(df)
    train, cal, test = split_dataset(df)
    save_splits(train, cal, test, output_dir)
    return train, cal, test


# ──────────────────────────── Self-test ────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("DATA LOADER SELF-TEST")
    print("=" * 60)

    # Quick smoke test with the configured path
    try:
        train_df, cal_df, test_df = run_data_pipeline()
        print(f"\n  train shape : {train_df.shape}")
        print(f"  cal shape   : {cal_df.shape}")
        print(f"  test shape  : {test_df.shape}")
        print(f"  columns     : {list(train_df.columns)}")
        print(f"  sample clause: {train_df['clause_text'].iloc[0][:120]}...")
        print("  [OK] Data loader pipeline completed successfully.")
    except FileNotFoundError as exc:
        print(f"  [WARN] Skipping live test - {exc}")
        print("  (This is expected if CUAD_v1.json is not downloaded yet.)")
    except Exception as exc:
        print(f"  [FAIL] Unexpected error: {exc}")
        raise
