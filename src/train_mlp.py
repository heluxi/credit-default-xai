"""Train the MLP and save the model, split and test predictions. Run with python -m src.train_mlp."""

import json
import os
import random
from importlib.metadata import version

# Needed before CUDA starts for repeatable matrix multiplication.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn

from src.common import CAPACITY, FIGURES, MODELS, RESULTS, SEED, choose_thresholds, evaluation, load_data, write_json
from src.credit_model import (
    RAW_FEATURES, TARGET, CreditMLP, CreditPredictor, canonicalize, make_preprocessor, tensor_probabilities,
)


def split_data(raw):
    indices = np.arange(len(raw))
    labels = raw[TARGET].to_numpy()
    train, holdout = train_test_split(
        indices, test_size=0.30, stratify=labels, random_state=SEED,
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, stratify=labels[holdout], random_state=SEED,
    )
    splits = {"train": train, "validation": validation, "test": test}
    if len(np.unique(np.concatenate(list(splits.values())))) != len(raw):
        raise ValueError("The split has repeated or missing source rows.")
    manifest = pd.concat([
        pd.DataFrame({
            "split": name, "split_position": np.arange(len(rows)),
            "source_row_index": rows, "ID": raw["ID"].to_numpy()[rows],
            "actual_default": labels[rows],
        })
        for name, rows in splits.items()
    ], ignore_index=True)
    return splits, manifest


def train_mlp(x_train, y_train, x_validation, y_validation, device):
    settings = {
        "hidden_layers": [128, 64, 32], "dropout": [0.25, 0.20],
        "batch_size": 256, "max_epochs": 80, "patience": 12,
        "learning_rate": 0.001, "weight_decay": 0.0001,
        "scheduler_factor": 0.5, "scheduler_patience": 4, "min_lr": 0.00001,
    }
    model = CreditMLP(x_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings["scheduler_factor"],
        patience=settings["scheduler_patience"], min_lr=settings["min_lr"],
    )
    x_train = torch.as_tensor(x_train, device=device, dtype=torch.float32)
    y_train = torch.as_tensor(y_train, device=device, dtype=torch.float32)
    x_validation = torch.as_tensor(x_validation, device=device, dtype=torch.float32)
    y_validation_tensor = torch.as_tensor(y_validation, device=device, dtype=torch.float32)
    history = []
    best_state, best_ap, best_epoch = None, -1.0, 0
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        running_loss = torch.zeros((), device=device)
        permutation = torch.randperm(len(x_train), device=device)
        used_lr = optimizer.param_groups[0]["lr"]
        for batch in permutation.split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * len(batch)

        model.eval()
        with torch.inference_mode():
            logits = model(x_validation)
            validation_loss = criterion(logits, y_validation_tensor).item()
            validation_scores = torch.sigmoid(logits).cpu().numpy()
        ap = float(average_precision_score(y_validation, validation_scores))
        history.append({
            "epoch": epoch, "train_loss": (running_loss / len(x_train)).item(),
            "validation_loss": validation_loss, "validation_average_precision": ap,
            "learning_rate": used_lr,
        })
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        scheduler.step(ap)
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:2d}: validation AP={ap:.5f}, best={best_ap:.5f}", flush=True)
        if epoch - best_epoch >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_state, pd.DataFrame(history), best_epoch, settings


def fairness_audit(test_raw, labels, scores, threshold):
    marriage = test_raw["MARRIAGE"].replace({0: 3})
    groups = {
        "SEX": test_raw["SEX"].map({1: "Male", 2: "Female"}),
        "AGE": pd.cut(
            test_raw["AGE"], [-np.inf, 30, 40, 50, np.inf],
            labels=["<30", "30–39", "40–49", "50+"], right=False,
        ),
        "MARRIAGE": marriage.map({1: "Married", 2: "Single", 3: "Others"}),
    }
    predicted = scores >= threshold
    rows = []
    for attribute, members in groups.items():
        if members.isna().any():
            raise ValueError(f"Unrecognised audit category for {attribute}.")
        for group in members.unique():
            mask = members.to_numpy() == group
            tn, fp, fn, tp = map(int, confusion_matrix(labels[mask], predicted[mask], labels=[0, 1]).ravel())
            negatives, positives = tn + fp, fn + tp
            total = negatives + positives
            rows.append({
                "attribute": attribute, "group": group, "threshold": threshold,
                "N": total, "N_neg": negatives, "N_pos": positives,
                "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                "FPR": fp / negatives if negatives else None,
                "FNR": fn / positives if positives else None,
                "selection_rate": (fp + tp) / total,
                "observed_default_rate": positives / total,
            })
    audit = pd.DataFrame(rows)
    order = ["Male", "Female", "<30", "30–39", "40–49", "50+", "Married", "Single", "Others"]
    return audit.sort_values("group", key=lambda column: column.map(order.index)).reset_index(drop=True)


def main():
    for directory in (MODELS, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    raw, digest = load_data()
    splits, manifest = split_data(raw)
    x_raw = raw.loc[:, list(RAW_FEATURES)]
    labels = raw[TARGET].to_numpy()
    preprocessor = make_preprocessor().fit(x_raw.iloc[splits["train"]])
    names = list(preprocessor.get_feature_names_out())
    x_train = np.asarray(preprocessor.transform(x_raw.iloc[splits["train"]]), dtype=np.float32)
    x_validation = np.asarray(preprocessor.transform(x_raw.iloc[splits["validation"]]), dtype=np.float32)
    y_train, y_validation = labels[splits["train"]], labels[splits["validation"]]
    model, state, history, best_epoch, settings = train_mlp(x_train, y_train, x_validation, y_validation, device)

    val_scores = tensor_probabilities(model, x_validation, device)
    thresholds = choose_thresholds(y_validation, val_scores)
    threshold = thresholds["capacity_f1"]
    joblib.dump(preprocessor, MODELS / "preprocessor.joblib")
    torch.save({
        "state_dict": state, "threshold": threshold,
        "raw_feature_names": list(RAW_FEATURES), "transformed_feature_names": names,
    }, MODELS / "mlp_credit.pt")
    write_json(MODELS / "feature_schema.json", {
        "raw_feature_names": list(RAW_FEATURES), "transformed_feature_names": names,
        "transformed_dtype": "float32", "target": TARGET, "class_order": [0, 1],
        "threshold": threshold,
    })
    manifest.to_csv(RESULTS / "split_manifest.csv", index=False)
    history.to_csv(RESULTS / "mlp_training_history.csv", index=False, float_format="%.12g")

    test_set = splits["test"]
    x_test_raw, y_test = x_raw.iloc[test_set], labels[test_set]
    saved = CreditPredictor(MODELS, device=device)
    test_scores = saved.predict_proba(x_test_raw)[:, 1]
    probabilities_tensor = tensor_probabilities(model, saved.transform(x_test_raw), device)
    np.testing.assert_array_equal(test_scores, probabilities_tensor)
    test_predictions = pd.DataFrame({
        "source_row_index": test_set, "ID": raw["ID"].to_numpy()[test_set],
        "actual_default": y_test, "score": test_scores.astype(np.float64),
        "predicted_default": (test_scores >= threshold).astype(int),
    })
    test_predictions.to_csv(RESULTS / "mlp_test_predictions.csv", index=False, float_format="%.17g")
    pd.DataFrame({
        "ID": raw["ID"].to_numpy()[splits["validation"]],
        "actual_default": y_validation, "score": val_scores.astype(np.float64),
    }).to_csv(RESULTS / "mlp_validation_predictions.csv", index=False, float_format="%.17g")
    audit = fairness_audit(x_test_raw, y_test, test_scores, threshold)
    audit.to_csv(RESULTS / "fairness_audit.csv", index=False, float_format="%.12g")

    canonical = canonicalize(x_raw)
    train_profiles = pd.MultiIndex.from_frame(canonical.iloc[splits["train"]])
    validation_profiles = pd.MultiIndex.from_frame(canonical.iloc[splits["validation"]])
    test_profiles = pd.MultiIndex.from_frame(canonical.iloc[test_set])
    summary = {
        "dataset_sha256": digest,
        "seed": SEED,
        "device": device_name,
        "packages": {name: version(name) for name in ("torch", "scikit-learn", "numpy", "pandas", "joblib", "matplotlib")},
        "review_capacity": list(CAPACITY),
        "threshold_rule": "Max validation F1 within selection capacity; higher threshold breaks ties.",
        "settings": settings,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "raw_feature_count": len(RAW_FEATURES),
        "model_input_dim": len(names),
        "split": {
            name: {"N": len(rows), "N_pos": int(labels[rows].sum()), "N_neg": int((labels[rows] == 0).sum())}
            for name, rows in splits.items()
        },
        "overlap_diagnostic": {
            "validation_rows_with_identical_train_profile": int(validation_profiles.isin(train_profiles).sum()),
            "test_rows_with_identical_train_profile": int(test_profiles.isin(train_profiles).sum()),
            "test_rows_with_identical_validation_profile": int(test_profiles.isin(validation_profiles).sum()),
            "test_marriage_code_0_in_others": int(x_test_raw["MARRIAGE"].eq(0).sum()),
        },
        "validation": {name: evaluation(y_validation, val_scores, value) for name, value in thresholds.items()},
        "test": {name: evaluation(y_test, test_scores, value) for name, value in thresholds.items()},
    }
    write_json(RESULTS / "mlp_metrics.json", summary)
    print(json.dumps({"best_epoch": best_epoch, "test": summary["test"]["capacity_f1"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
