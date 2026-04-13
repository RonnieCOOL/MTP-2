"""
config.py — Central Configuration for Conformal Prediction Legal NLP Project
=============================================================================
All hyperparameters, paths, and settings in one place.
Change a value here instead of hunting through six files.
"""

import torch

# ──────────────────────────── Data Settings ────────────────────────────
DATA_PATH: str = "CUAD_v1/CUAD_v1.json"
PROCESSED_DIR: str = "data/processed/"
TRAIN_RATIO: float = 0.60
CALIBRATION_RATIO: float = 0.20   # conformal prediction needs a held-out calibration set
TEST_RATIO: float = 0.20
RANDOM_SEED: int = 42

# ──────────────────────────── Model Settings ───────────────────────────
MODEL_NAME: str = "nlpaueb/legal-bert-base-uncased"   # HuggingFace model ID
MAX_LENGTH: int = 256       # max token length for clauses
BATCH_SIZE: int = 16
NUM_LABELS: int = 3         # HIGH, MEDIUM, LOW
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# ──────────────────────────── Fine-Tuning Settings ─────────────────────
LEARNING_RATE: float = 2e-5         # AdamW learning rate
NUM_EPOCHS: int = 3                 # 3 epochs — standard for BERT fine-tuning
WEIGHT_DECAY: float = 0.01          # L2 regularisation
WARMUP_RATIO: float = 0.1           # linear LR warmup over first 10 % of steps
FINETUNED_MODEL_DIR: str = "outputs/model/"   # checkpoint directory

# ──────────────────────────── Conformal Settings ───────────────────────
ALPHA: float = 0.10                                   # error rate → 90 % coverage
ALPHA_VALUES: list[float] = [0.05, 0.10, 0.15, 0.20]  # for sweep experiments

# ──────────────────────────── Label Mapping ────────────────────────────
# Maps ALL 41 fine-grained CUAD clause categories → 3 risk tiers.
# Casing matches the CUAD v1 JSON exactly.
RISK_CATEGORIES: dict[str, list[str]] = {
    "HIGH": [
        "Unlimited/All-You-Can-Eat-License",       # unrestricted licensing
        "Irrevocable Or Perpetual License",         # cannot be revoked
        "Ip Ownership Assignment",                  # IP transfer
        "Non-Compete",                              # restricts competition
        "Termination For Convenience",              # unilateral termination right
        "Rofr/Rofo/Rofn",                           # preferential deal rights
        "Change Of Control",                        # triggered by M&A events
        "Anti-Assignment",                          # restricts contract transfer
        "Uncapped Liability",                       # unlimited financial exposure
        "Cap On Liability",                         # liability ceiling (still risk-relevant)
        "Non-Transferable License",                 # restricts license transfer
        "Exclusivity",                              # exclusive dealing obligations
        "Source Code Escrow",                       # IP access contingency
        "Liquidated Damages",                       # pre-set damage amounts
    ],
    "MEDIUM": [
        "Audit Rights",                             # inspection rights
        "Insurance",                                # coverage requirements
        "Notice Period To Terminate Renewal",       # termination notice conditions
        "Most Favored Nation",                      # pricing parity clause
        "Volume Restriction",                       # quantity limitations
        "Minimum Commitment",                       # mandatory purchase/service levels
        "Post-Termination Services",                # obligations after termination
        "Covenant Not To Sue",                      # waiver of litigation rights
        "Third Party Beneficiary",                  # third-party rights
        "License Grant",                            # scope of license
        "Affiliate License-Licensee",               # licensee affiliate rights
        "Affiliate License-Licensor",               # licensor affiliate rights
        "Joint Ip Ownership",                       # shared IP ownership
    ],
    "LOW": [
        "Governing Law",                            # jurisdiction clause
        "Renewal Term",                             # auto-renewal terms
        "No-Solicit Of Customers",                  # customer non-solicitation
        "No-Solicit Of Employees",                  # employee non-solicitation
        "Price Restrictions",                       # pricing constraints
        "Warranty Duration",                        # warranty time period
        "Competitive Restriction Exception",        # carve-outs from non-compete
        "Non-Disparagement",                        # no negative statements
        "Revenue/Profit Sharing",                   # revenue split terms
        "Document Name",                            # contract title / metadata
        "Parties",                                  # party identification
        "Agreement Date",                           # contract date
        "Effective Date",                           # when contract takes effect
        "Expiration Date",                          # when contract ends
    ],
}

# Convenience reverse-lookup: clause_category → risk tier
LABEL_TO_TIER: dict[str, str] = {}
for _tier, _categories in RISK_CATEGORIES.items():
    for _cat in _categories:
        LABEL_TO_TIER[_cat.lower()] = _tier

# Integer encoding: LOW=0, MEDIUM=1, HIGH=2
TIER_TO_INT: dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
INT_TO_TIER: dict[int, str] = {v: k for k, v in TIER_TO_INT.items()}

# ──────────────────────────── Output Paths ─────────────────────────────
SCORES_PATH: str = "outputs/scores/softmax_scores.npy"
METRICS_PATH: str = "outputs/results/metrics.json"
FIGURES_DIR: str = "outputs/figures/"


# ──────────────────────────── Self-test ────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("CONFIG SELF-TEST")
    print("=" * 60)
    print(f"  DATA_PATH        : {DATA_PATH}")
    print(f"  MODEL_NAME       : {MODEL_NAME}")
    print(f"  DEVICE           : {DEVICE}")
    print(f"  ALPHA            : {ALPHA}")
    print(f"  TRAIN / CAL / TEST : {TRAIN_RATIO} / {CALIBRATION_RATIO} / {TEST_RATIO}")
    print(f"  Risk tiers       : {list(RISK_CATEGORIES.keys())}")
    print(f"  Categories mapped: {len(LABEL_TO_TIER)}")
    assert abs(TRAIN_RATIO + CALIBRATION_RATIO + TEST_RATIO - 1.0) < 1e-9, \
        "Split ratios must sum to 1.0"
    print("  [OK] All checks passed.")
