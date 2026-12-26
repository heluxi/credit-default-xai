"""Do sex, age and marital status drive the group gaps? Run with python -m src.fairness.

(1) Change only the recorded field and score again with the saved MLP.
(2) Retrain with and without the three fields. The retrained models are discarded.
"""

import contextlib
import io

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common import RESULTS, choose_thresholds, load_experiment, write_json
from src.credit_model import RAW_FEATURES, TARGET
from src.train_mlp import train_mlp

SEEDS = range(5)


def gaps(raw, y, flagged):
    def rate(mask):
        return 100 * flagged[mask].mean()
    male, female = raw.SEX.eq(1).to_numpy(), raw.SEX.eq(2).to_numpy()
    young, thirties = raw.AGE.lt(30).to_numpy(), raw.AGE.between(30, 39).to_numpy()
    return rate(male & (y == 0)) - rate(female & (y == 0)), rate(young & (y == 1)) - rate(thirties & (y == 1))


def main():
    raw, ids, predictor = load_experiment()
    x = {n: raw.loc[i, list(RAW_FEATURES)] for n, i in ids.items()}
    y = {n: raw.loc[i, TARGET].to_numpy() for n, i in ids.items()}
    test = x["test"]
    base = predictor.predict(test)
    out = {"flip": {}}
    for field, swap in (("SEX", {1: 2, 2: 1}), ("MARRIAGE", {1: 2, 2: 1})):
        rows = test.loc[test[field].isin([1, 2])]
        before = base[test[field].isin([1, 2]).to_numpy()]
        edited = predictor.predict(rows.assign(**{field: rows[field].map(swap)}))
        shift = predictor.predict_proba(rows.assign(**{field: rows[field].map(swap)}))[:, 1] - predictor.predict_proba(rows)[:, 1]
        out["flip"][field] = {"n": len(rows), "flags_changed": int((before != edited).sum()),
                              "mean_abs_score_change": float(np.abs(shift).mean()),
                              "mean_change_1_to_2": float(shift[rows[field].eq(1).to_numpy()].mean())}
    names = predictor.feature_names_out_
    encoded = {n: predictor.transform(f) for n, f in x.items()}
    keep = np.array([not (n == "AGE" or n.startswith(("SEX_", "MARRIAGE_"))) for n in names])
    print("removed", list(names[~keep]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in SEEDS:
        for label, mask in (("all 23 fields", np.ones(len(names), bool)), ("without the three", keep)):
            np.random.seed(seed), torch.manual_seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                model = train_mlp(encoded["train"][:, mask], y["train"], encoded["validation"][:, mask], y["validation"], device)[0]
            with torch.inference_mode():
                score = {n: torch.sigmoid(model(torch.as_tensor(encoded[n][:, mask], device=device))).cpu().numpy()
                         for n in ("validation", "test")}
            cutoff = choose_thresholds(y["validation"], score["validation"])["capacity_f1"]
            flagged = score["test"] >= cutoff
            sex, age = gaps(test, y["test"], flagged)
            # The same number of reviews for every model, so a change in the cutoff cannot explain the result.
            quota = np.zeros(len(flagged), bool)
            quota[np.argsort(-score["test"], kind="stable")[:int(base.sum())]] = True
            sex_quota, age_quota = gaps(test, y["test"], quota)
            rows.append({"seed": seed, "model": label, "roc_auc": roc_auc_score(y["test"], score["test"]),
                         "ap": average_precision_score(y["test"], score["test"]), "selection": flagged.mean(),
                         "sex_fpr_gap_pp": sex, "age_fnr_gap_pp": age,
                         "sex_fpr_gap_same_quota_pp": sex_quota, "age_fnr_gap_same_quota_pp": age_quota})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "fairness_retrain.csv", index=False)
    out["saved_model_gaps"] = gaps(test, y["test"], base.astype(bool))
    means = table.groupby("model").mean(numeric_only=True).drop(columns="seed")
    out["retrain_mean"] = means.to_dict("index")
    out["retrain_sd"] = table.groupby("model").std(numeric_only=True).drop(columns="seed").to_dict("index")
    write_json(RESULTS / "fairness_tests.json", out)
    print(table.round(4).to_string()), print(means.round(4).to_string()), print(out["flip"], out["saved_model_gaps"])


if __name__ == "__main__":
    main()
