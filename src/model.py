"""
model.py — LegalBERT Fine-Tuning, Inference & Softmax Score Extraction
========================================================================
Loads a pre-trained LegalBERT model (``nlpaueb/legal-bert-base-uncased``)
for sequence classification (3 labels: LOW, MEDIUM, HIGH).

**New in this version**: the classification head is **fine-tuned** on the
CUAD training split before inference.  Without fine-tuning, the randomly
initialised head produces near-random predictions (~24 % accuracy on 3
classes) and all conformal prediction sets contain every class.

Pipeline:
    1. ``load_model``         → download / cache the base model
    2. ``fine_tune_model``    → train the classifier head on train.csv
    3. ``get_softmax_scores`` → batched inference → softmax probability matrix
    4. ``save_scores / load_scores``  → persist / reload ``.npy`` files
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.functional import softmax
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════
#  Dataset helper
# ═══════════════════════════════════════════════════════════════════════════

class ClauseDataset(Dataset):
    """PyTorch Dataset for clause-level classification.

    Tokenizes texts on construction and yields
    ``{input_ids, attention_mask, labels}`` dictionaries.

    Parameters
    ----------
    texts : list[str]
        Raw clause strings.
    labels : np.ndarray | list[int]
        Integer-encoded risk-tier labels.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer matching the loaded model.
    max_length : int
        Maximum token length for truncation/padding.
    """

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray | list[int],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = config.MAX_LENGTH,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(
            labels if isinstance(labels, list) else labels.tolist(),
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ═══════════════════════════════════════════════════════════════════════════
#  Step 1: Load base model and tokenizer
# ═══════════════════════════════════════════════════════════════════════════

def load_model(
    model_name: str = config.MODEL_NAME,
    num_labels: int = config.NUM_LABELS,
    device: str = config.DEVICE,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Download (or load from cache) a HuggingFace sequence-classification model.

    .. note::
       The model is returned in **training mode**.  Call ``model.eval()``
       before inference (handled automatically by :func:`get_softmax_scores`).

    Parameters
    ----------
    model_name : str
        HuggingFace Hub model identifier.
    num_labels : int
        Number of output labels for the classification head.
    device : str
        ``"cuda"`` or ``"cpu"``.

    Returns
    -------
    tuple[PreTrainedModel, PreTrainedTokenizerBase]
        ``(model, tokenizer)`` — model is moved to *device*.

    Raises
    ------
    OSError
        If the model cannot be downloaded or loaded from cache.
    """
    print(f"[model] Loading tokenizer for '{model_name}' ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"[model] Loading model (num_labels={num_labels}) on {device} ...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,  # classification head will be re-initialised
    )
    model = model.to(device)
    # NOTE: model stays in train() mode — caller decides when to eval()
    print(f"[model] Model ready -- {sum(p.numel() for p in model.parameters()):,} parameters")
    return model, tokenizer


# ═══════════════════════════════════════════════════════════════════════════
#  Step 2: Fine-tune the classification head
# ═══════════════════════════════════════════════════════════════════════════

def fine_tune_model(
    train_texts: list[str],
    train_labels: np.ndarray,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    val_texts: list[str] | None = None,
    val_labels: np.ndarray | None = None,
    device: str = config.DEVICE,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    num_epochs: int = config.NUM_EPOCHS,
    weight_decay: float = config.WEIGHT_DECAY,
    warmup_ratio: float = config.WARMUP_RATIO,
) -> PreTrainedModel:
    """Fine-tune the model on labelled training data.

    Uses AdamW with linear warmup and linear decay.  If *val_texts* and
    *val_labels* are provided, per-epoch validation accuracy is reported.

    Parameters
    ----------
    train_texts : list[str]
        Training clause texts.
    train_labels : np.ndarray
        Integer-encoded labels, shape ``(N_train,)``.
    model : PreTrainedModel
        Model returned by :func:`load_model`.
    tokenizer : PreTrainedTokenizerBase
        Matching tokenizer.
    val_texts, val_labels : optional
        Validation (calibration) texts and labels for per-epoch accuracy.
    device : str
        ``"cuda"`` or ``"cpu"``.
    batch_size : int
        Training batch size.
    lr : float
        Peak learning rate.
    num_epochs : int
        Number of training epochs.
    weight_decay : float
        L2 regularisation.
    warmup_ratio : float
        Fraction of total steps used for linear warmup.

    Returns
    -------
    PreTrainedModel
        The fine-tuned model (still on *device*).
    """
    print(f"\n[model] ╔══════════════════════════════════════════════╗")
    print(f"[model] ║  Fine-tuning LegalBERT ({num_epochs} epochs)          ║")
    print(f"[model] ╚══════════════════════════════════════════════╝")
    print(f"[model]   lr={lr}  batch_size={batch_size}  "
          f"weight_decay={weight_decay}  warmup={warmup_ratio}")

    # ── Build DataLoader ──────────────────────────────────────────────
    train_dataset = ClauseDataset(train_texts, train_labels, tokenizer)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=False,
    )

    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)

    # ── Optimizer & Scheduler ─────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Training loop ─────────────────────────────────────────────────
    model.train()
    t0 = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        n_batches = 0

        pbar = tqdm(
            train_loader,
            desc=f"[model] Epoch {epoch}/{num_epochs}",
            leave=True,
        )
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        # ── Per-epoch validation ──────────────────────────────────────
        val_msg = ""
        if val_texts is not None and val_labels is not None:
            val_acc = _quick_accuracy(model, tokenizer, val_texts, val_labels, device, batch_size)
            val_msg = f"  val_acc={val_acc:.4f}"

        print(f"[model]   Epoch {epoch}/{num_epochs}  "
              f"avg_loss={avg_loss:.4f}{val_msg}  "
              f"elapsed={elapsed:.1f}s")

    total_time = time.time() - t0
    print(f"[model] Fine-tuning complete in {total_time:.1f}s")
    return model


def _quick_accuracy(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    labels: np.ndarray,
    device: str,
    batch_size: int,
) -> float:
    """Quick argmax accuracy on a dataset (used for per-epoch validation).

    Parameters
    ----------
    model, tokenizer, texts, labels, device, batch_size
        Standard parameters.

    Returns
    -------
    float
        Fraction of correct argmax predictions.
    """
    model.eval()
    all_preds: list[int] = []
    dataset = ClauseDataset(texts, labels, tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().tolist())

    model.train()  # switch back to training mode
    return float(np.mean(np.array(all_preds) == labels))


# ═══════════════════════════════════════════════════════════════════════════
#  Step 2b: Save / Load fine-tuned checkpoint
# ═══════════════════════════════════════════════════════════════════════════

def save_finetuned_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    path: str = config.FINETUNED_MODEL_DIR,
) -> None:
    """Persist a fine-tuned model and tokenizer to disk.

    Parameters
    ----------
    model : PreTrainedModel
        Fine-tuned model.
    tokenizer : PreTrainedTokenizerBase
        Matching tokenizer.
    path : str
        Directory to save into.
    """
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"[model] Saved fine-tuned model → {path}")


def load_finetuned_model(
    path: str = config.FINETUNED_MODEL_DIR,
    device: str = config.DEVICE,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a previously fine-tuned model from a checkpoint directory.

    Parameters
    ----------
    path : str
        Directory containing the saved model files.
    device : str
        ``"cuda"`` or ``"cpu"``.

    Returns
    -------
    tuple[PreTrainedModel, PreTrainedTokenizerBase]
        ``(model, tokenizer)`` — model is in **eval** mode on *device*.

    Raises
    ------
    FileNotFoundError
        If *path* does not contain a valid checkpoint.
    """
    if not os.path.isdir(path) or not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(
            f"No fine-tuned checkpoint found at '{path}'.  "
            "Run the fine-tuning step first."
        )
    print(f"[model] Loading fine-tuned model from {path} ...")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model = model.to(device)
    model.eval()
    print(f"[model] Fine-tuned model loaded -- {sum(p.numel() for p in model.parameters()):,} parameters")
    return model, tokenizer


def has_finetuned_checkpoint(path: str = config.FINETUNED_MODEL_DIR) -> bool:
    """Check whether a fine-tuned checkpoint exists.

    Parameters
    ----------
    path : str
        Checkpoint directory.

    Returns
    -------
    bool
    """
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json"))


# ═══════════════════════════════════════════════════════════════════════════
#  Step 3: Tokenize a batch (unchanged)
# ═══════════════════════════════════════════════════════════════════════════

def tokenize_batch(
    texts: list[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = config.MAX_LENGTH,
) -> dict[str, torch.Tensor]:
    """Tokenize a list of clause texts into model-ready tensors.

    Parameters
    ----------
    texts : list[str]
        Raw clause texts.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer that matches the loaded model.
    max_length : int
        Maximum token length (clauses are truncated / padded to this).

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with ``input_ids``, ``attention_mask``, etc.
    """
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return encoded


# ═══════════════════════════════════════════════════════════════════════════
#  Step 4: Batched forward pass → softmax scores
# ═══════════════════════════════════════════════════════════════════════════

def get_softmax_scores(
    texts: list[str],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str = config.DEVICE,
    batch_size: int = config.BATCH_SIZE,
) -> np.ndarray:
    """Run inference on *texts* and return softmax probability matrix.

    The model is set to ``eval()`` mode automatically.

    Parameters
    ----------
    texts : list[str]
        All clause texts to score.
    model : PreTrainedModel
        Classification model (fine-tuned or base).
    tokenizer : PreTrainedTokenizerBase
        Matching tokenizer.
    device : str
        ``"cuda"`` or ``"cpu"``.
    batch_size : int
        Number of samples per forward pass.

    Returns
    -------
    np.ndarray
        Array of shape ``(len(texts), num_labels)`` where each row is
        ``[P(LOW), P(MEDIUM), P(HIGH)]``.
    """
    model.eval()  # ensure inference mode

    all_probs: list[np.ndarray] = []
    n_batches = (len(texts) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(texts), batch_size),
                  total=n_batches, desc="[model] Inference"):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenize_batch(batch_texts, tokenizer)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits                     # (batch, num_labels)
            probs = softmax(logits, dim=1)              # (batch, num_labels)

        all_probs.append(probs.cpu().numpy())

    scores = np.concatenate(all_probs, axis=0)          # (N, num_labels)
    print(f"[model] Computed softmax scores: shape {scores.shape}")
    return scores


# ═══════════════════════════════════════════════════════════════════════════
#  Step 5: Save / Load scores (unchanged)
# ═══════════════════════════════════════════════════════════════════════════

def save_scores(scores: np.ndarray, path: str = config.SCORES_PATH) -> None:
    """Persist a softmax-score matrix as a ``.npy`` file.

    Parameters
    ----------
    scores : np.ndarray
        Softmax scores of shape ``(N, num_labels)``.
    path : str
        Output ``.npy`` file path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, scores)
    print(f"[model] Saved scores ({scores.shape}) -> {path}")


def load_scores(path: str = config.SCORES_PATH) -> np.ndarray:
    """Load a previously saved softmax-score matrix.

    Parameters
    ----------
    path : str
        Path to a ``.npy`` file.

    Returns
    -------
    np.ndarray
        Softmax scores of shape ``(N, num_labels)``.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Scores file not found at '{path}'.  "
            "Run the model inference step first (main.py or model.py)."
        )
    scores = np.load(path)
    print(f"[model] Loaded scores ({scores.shape}) from {path}")
    return scores


# ──────────────────────────── Self-test ────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("MODEL SELF-TEST")
    print("=" * 60)

    # 1. Load model
    model, tokenizer = load_model()

    # 2. Dummy forward pass with a few sample clauses
    sample_clauses = [
        "Either party may terminate this Agreement for convenience upon thirty days' written notice.",
        "The governing law of this contract shall be the State of Delaware.",
        "The Contractor shall maintain comprehensive general liability insurance.",
    ]
    scores = get_softmax_scores(sample_clauses, model, tokenizer)
    print(f"\n  Score matrix shape: {scores.shape}")
    for i, clause in enumerate(sample_clauses):
        probs = scores[i]
        pred = config.INT_TO_TIER[int(np.argmax(probs))]
        print(f"  [{pred}]  P(L)={probs[0]:.3f}  P(M)={probs[1]:.3f}  P(H)={probs[2]:.3f}  "
              f"| {clause[:60]}…")

    # 3. Save / reload round-trip
    test_path = "outputs/scores/_selftest_scores.npy"
    save_scores(scores, test_path)
    reloaded = load_scores(test_path)
    assert np.allclose(scores, reloaded), "Round-trip mismatch!"
    os.remove(test_path)
    print("  [OK] Model self-test passed.")
