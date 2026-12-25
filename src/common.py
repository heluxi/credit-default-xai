"""Paths, data loading and evaluation helpers shared by every step."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.credit_model import RAW_FEATURES, TARGET, CreditPredictor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "UCI_Credit_Card.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DATA_SHA256 = "a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1"
SEED = 42
CAPACITY = (0.15, 0.30)


def load_data():
    """Return the raw table and its checksum. Stops if the file differs from the one used in the report."""
    # Git on Windows may change line endings, so they are unified before the check.
    digest = hashlib.sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError("data/UCI_Credit_Card.csv differs from the file used in the report.")
    raw = pd.read_csv(DATA)
    if list(raw.columns) != ["ID", *RAW_FEATURES, TARGET] or raw.shape != (30000, 25):
        raise ValueError("Unexpected dataset schema.")
    return raw, digest


def load_split():
    """Customer IDs of the training, validation and test sets."""
    manifest = pd.read_csv(RESULTS / "split_manifest.csv")
    return {name: rows.ID.to_numpy() for name, rows in manifest.groupby("split")}


def load_experiment():
    """Raw table indexed by customer ID, the split, and the trained model."""
    return load_data()[0].set_index("ID"), load_split(), CreditPredictor(MODELS)


def load_test_scores():
    return pd.read_csv(RESULTS / "mlp_test_predictions.csv", float_precision="round_trip")


def choose_thresholds(labels, scores):
    """Maximise validation F1 while flagging 15% to 30% of customers. Exact ties take the higher cutoff."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) > 0,
    )
    counts = len(scores) - np.searchsorted(np.sort(scores), thresholds, side="left")
    shares = counts / len(scores)
    valid = np.flatnonzero((shares >= CAPACITY[0]) & (shares <= CAPACITY[1]))
    if not len(valid):
        raise ValueError("No validation cutoff meets the review capacity.")

    def best(candidates):
        ties = candidates[np.isclose(f1[candidates], f1[candidates].max(), atol=1e-12, rtol=0)]
        return float(thresholds[ties[-1]])

    return {"capacity_f1": best(valid), "default_0_5": 0.5, "unconstrained_f1": best(np.arange(len(thresholds)))}


def evaluation(labels, scores, threshold):
    scores = np.asarray(scores, dtype=np.float64)
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "brier_score": float(brier_score_loss(labels, scores)),
        "selection_rate": float(predicted.mean()),
        "n_selected": int(predicted.sum()),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
