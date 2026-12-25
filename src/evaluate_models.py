"""Evaluate the saved models: baselines, uncertainty, calibration, group gaps and payment timing.

Run with python -m src.evaluate_models.
"""

import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from src.common import RESULTS, choose_thresholds, evaluation, load_experiment, write_json
from src.credit_model import RAW_FEATURES, TARGET
from src.train_mlp import train_mlp

BOOTSTRAPS = 2000


def summary(labels, scores, threshold):
    return {**evaluation(labels, scores, threshold),
            "accuracy": float(accuracy_score(labels, np.asarray(scores) >= threshold))}


def calibration_error(labels, scores, bins=10):
    groups = pd.qcut(scores, bins, labels=False, duplicates="drop")
    table = pd.DataFrame({"score": scores, "label": labels}).groupby(groups).agg(
        mean_score=("score", "mean"), observed=("label", "mean"), n=("label", "size"))
    return float((table.n * (table.mean_score - table.observed).abs()).sum() / table.n.sum()), table


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def main():
    data, ids, predictor = load_experiment()
    x = {name: data.loc[i, list(RAW_FEATURES)] for name, i in ids.items()}
    y = {name: data.loc[i, TARGET].to_numpy() for name, i in ids.items()}
    encoded = {name: predictor.transform(frame) for name, frame in x.items()}
    mlp = {name: predictor.predict_proba(frame)[:, 1].astype(float) for name, frame in x.items()}
    out = {"mlp": {name: summary(y[name], mlp[name], predictor.threshold) for name in x},
           "mlp_test_at_0.5": summary(y["test"], mlp["test"], 0.5),
           "majority_test_accuracy": float(1 - y["test"].mean()),
           "trainable_parameters": sum(p.numel() for p in predictor.model.parameters())}
    scores = {"mlp": mlp["test"]}
    for name, model in (("logistic_regression", LogisticRegression(max_iter=5000)),
                        ("gradient_boosting", HistGradientBoostingClassifier(
                            learning_rate=0.05, max_iter=150, random_state=42))):
        model.fit(encoded["train"], y["train"])
        cutoff = choose_thresholds(y["validation"], model.predict_proba(encoded["validation"])[:, 1])["capacity_f1"]
        scores[name] = model.predict_proba(encoded["test"])[:, 1]
        out[name] = {"test": summary(y["test"], scores[name], cutoff)}
    ebm = pd.read_csv(RESULTS / "ebm_test_predictions.csv").set_index("ID").loc[ids["test"], "score"].to_numpy()
    ebm_validation = pd.read_csv(RESULTS / "ebm_validation_predictions.csv")
    scores["ebm"] = ebm
    out["ebm"] = {"test": summary(y["test"], ebm, choose_thresholds(
        ebm_validation.actual_default.to_numpy(), ebm_validation.score.to_numpy())["capacity_f1"])}

    rng = np.random.default_rng(42)
    labels = y["test"]
    draws = {name: [] for name in scores}
    for _ in range(BOOTSTRAPS):
        rows = rng.integers(0, len(labels), len(labels))
        for name, values in scores.items():
            draws[name].append((roc_auc_score(labels[rows], values[rows]),
                                average_precision_score(labels[rows], values[rows])))
    draws = {name: np.array(values) for name, values in draws.items()}
    out["bootstrap_95"] = {name: {"roc_auc": interval(v[:, 0]), "ap": interval(v[:, 1])} for name, v in draws.items()}
    out["bootstrap_mlp_minus"] = {
        name: {"roc_auc": interval(draws["mlp"][:, 0] - v[:, 0]), "ap": interval(draws["mlp"][:, 1] - v[:, 1])}
        for name, v in draws.items() if name != "mlp"}
    out["calibration_error"], table = calibration_error(labels, mlp["test"])
    table.to_csv(RESULTS / "calibration.csv", index=False)

    # Subgroup gaps with 95% intervals for a difference of two proportions.
    test, flagged = x["test"], mlp["test"] >= predictor.threshold
    age = pd.cut(test.AGE, [0, 29, 39, 49, 200], labels=["Under 30", "30-39", "40-49", "50 or older"])
    marriage = test.MARRIAGE.map({0: "Other", 1: "Married", 2: "Single", 3: "Other"})
    gaps = []
    for attribute, group, a, b in (("SEX", test.SEX.map({1: "Male", 2: "Female"}), "Male", "Female"),
                                   ("AGE", age, "30-39", "Under 30"), ("MARRIAGE", marriage, "Married", "Single")):
        for metric, base, wrong in (("FPR", labels == 0, flagged), ("FNR", labels == 1, ~flagged)):
            p, n = zip(*[(wrong[base & (group == g).to_numpy()].mean(), (base & (group == g).to_numpy()).sum())
                         for g in (a, b)])
            half = 1.96 * np.sqrt(sum(q * (1 - q) / m for q, m in zip(p, n)))
            gaps.append({"attribute": attribute, "metric": metric, "contrast": f"{a} minus {b}",
                         "gap_pp": 100 * (p[0] - p[1]), "low_pp": 100 * (p[0] - p[1] - half),
                         "high_pp": 100 * (p[0] - p[1] + half)})
    pd.DataFrame(gaps).to_csv(RESULTS / "fairness_gaps.csv", index=False)

    # Which statement does each payment settle?
    timing = []
    for i in range(1, 6):
        paid = data[f"PAY_AMT{i}"]
        timing.append({"payment": f"PAY_AMT{i}",
                       "equal_to_same_month_bill": int((paid.gt(0) & paid.eq(data[f"BILL_AMT{i}"])).sum()),
                       "equal_to_previous_bill": int((paid.gt(0) & paid.eq(data[f"BILL_AMT{i + 1}"])).sum())})
    pd.DataFrame(timing).to_csv(RESULTS / "payment_timing.csv", index=False)
    duly = data.loc[data.PAY_0.eq(-1) & data.PAY_AMT1.eq(0)]
    out["duly_with_zero_payment"] = {"n": len(duly), "positive_september_bill": int(duly.BILL_AMT1.gt(0).sum()),
                                     "positive_august_bill": int(duly.BILL_AMT2.gt(0).sum())}

    if torch.cuda.is_available():
        # Timing only. The retrained weights are discarded.
        torch.manual_seed(42)
        started = time.time()
        train_mlp(encoded["train"], y["train"], encoded["validation"], y["validation"], torch.device("cuda"))
        out["retrain_seconds"] = time.time() - started
    write_json(RESULTS / "evaluation.json", out)
    for name in ("mlp", "logistic_regression", "gradient_boosting", "ebm"):
        for split, m in out[name].items():
            print(name, split, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    print({k: v for k, v in out.items() if k not in ("mlp", "logistic_regression", "gradient_boosting", "ebm")})
    print(pd.DataFrame(gaps).round(2).to_string(), "\n", pd.DataFrame(timing).to_string())


if __name__ == "__main__":
    main()
