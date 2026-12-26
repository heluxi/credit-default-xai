"""TCAV on the saved MLP: does it use the concept "persistent arrears"? Run with python -m src.concept.

Writes the main test (tcav.json), stricter comparison groups (check_concept.json) and the same test at the
first hidden layer (check_layers.json).
"""

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.common import RESULTS, load_experiment, write_json
from src.credit_model import RAW_FEATURES, TARGET

RUNS, EXAMPLES = 50, 300


def alignment(gradient):
    """Mean cosine between each customer's gradient and the average direction (1 = all point the same way)."""
    unit = gradient / np.linalg.norm(gradient, axis=1, keepdims=True)
    centre = unit.mean(axis=0)
    return float((unit @ (centre / np.linalg.norm(centre))).mean())


def persistent_arrears():
    raw, ids, predictor = load_experiment()
    network = predictor.model.network
    # Layers 0-9 end with the ReLU of the 32-unit layer. Layer 10 is linear, so gradients are taken
    # at the 64-unit ReLU output (layer 6) where the remaining network is still non-linear.
    lower, upper = network[:7], network[7:]

    def activations(accounts):
        with torch.no_grad():
            return lower(torch.from_numpy(predictor.transform(raw.loc[accounts, list(RAW_FEATURES)])))

    recent = ["PAY_0", "PAY_2", "PAY_3", "PAY_4"]
    late = raw[recent].gt(0).sum(axis=1)
    train = pd.Index(ids["train"])
    concept, others = train[late.loc[train].ge(3)], train[late.loc[train].lt(3)]
    test = pd.Index(ids["test"])
    scores = predictor.predict_proba(raw.loc[test, list(RAW_FEATURES)])[:, 1]
    flagged = test[scores >= predictor.threshold]

    def gradients(accounts):
        hidden = activations(accounts).requires_grad_(True)
        return torch.autograd.grad(upper(hidden).sum(), hidden)[0].numpy()

    gradient = gradients(flagged)
    gradient_defaulted = gradients(test[raw.loc[test, TARGET].eq(1)])

    def run(positive, negative, seed):
        rng = np.random.default_rng(seed)
        a = activations(rng.choice(positive, EXAMPLES, replace=False)).numpy()
        b = activations(rng.choice(negative, EXAMPLES, replace=False)).numpy()
        x, y = np.vstack([a, b]), np.r_[np.ones(EXAMPLES), np.zeros(EXAMPLES)]
        fit_x, held_x, fit_y, held_y = train_test_split(x, y, test_size=0.33, stratify=y, random_state=seed)
        model = LogisticRegression(C=0.01, max_iter=2000).fit(fit_x, fit_y)
        return (model.score(held_x, held_y), float((gradient @ model.coef_[0] > 0).mean()),
                float((gradient_defaulted @ model.coef_[0] > 0).mean()))

    real = np.array([run(concept, others, s) for s in range(RUNS)])
    chance = np.array([run(train, train, 1000 + s) for s in range(RUNS)])
    out = {"concept": "at least 3 positive repayment codes among June to September", "layer": "64-unit hidden layer",
           "train_with_concept": len(concept), "test_with_concept": int(late.loc[test].ge(3).sum()),
           "flagged_accounts": len(flagged), "runs": RUNS, "examples_per_class": EXAMPLES,
           "cav_accuracy": float(real[:, 0].mean()), "tcav_mean": float(real[:, 1].mean()), "tcav_sd": float(real[:, 1].std(ddof=1)),
           "random_cav_accuracy": float(chance[:, 0].mean()), "random_tcav_mean": float(chance[:, 1].mean()),
           "random_tcav_sd": float(chance[:, 1].std(ddof=1)),
           # Rank test, because the random scores pile up near 0 and 1.
           "p_value_mann_whitney": float(mannwhitneyu(real[:, 1], chance[:, 1]).pvalue),
           "tcav_mean_actual_defaulters": float(real[:, 2].mean()),
           "random_tcav_mean_actual_defaulters": float(chance[:, 2].mean()),
           "gradient_alignment": alignment(gradient)}
    return out


def comparison_groups():
    """Stricter controls: persistent lateness against occasional lateness."""
    raw, ids, predictor = load_experiment()
    network = predictor.model.network
    lower, upper = network[:7], network[7:]
    encoded = {n: torch.from_numpy(predictor.transform(raw.loc[ids[n], list(RAW_FEATURES)])) for n in ("train", "test")}
    with torch.no_grad():
        hidden_train, hidden_test = lower(encoded["train"]).numpy(), lower(encoded["test"])
    flagged = predictor.predict(raw.loc[ids["test"], list(RAW_FEATURES)]).astype(bool)
    point = hidden_test[torch.from_numpy(flagged)].requires_grad_(True)
    gradient = torch.autograd.grad(upper(point).sum(), point)[0].numpy()
    late = raw.loc[ids["train"], ["PAY_0", "PAY_2", "PAY_3", "PAY_4"]].gt(0).sum(axis=1).to_numpy()
    groups = {"three_or_more": late >= 3, "one_or_two": np.isin(late, (1, 2)), "none": late == 0, "all": late >= 0}

    def test(positive, negative, offset=0, runs=50, n=300):
        accuracy, tcav = [], []
        for seed in range(offset, offset + runs):
            rng = np.random.default_rng(seed)
            rows = np.r_[rng.choice(np.flatnonzero(groups[positive]), n, replace=False), rng.choice(np.flatnonzero(groups[negative]), n, replace=False)]
            label = np.r_[np.ones(n), np.zeros(n)]
            fx, hx, fy, hy = train_test_split(hidden_train[rows], label, test_size=0.33, stratify=label, random_state=seed)
            model = LogisticRegression(C=0.01, max_iter=2000).fit(fx, fy)
            accuracy.append(model.score(hx, hy)), tcav.append(float((gradient @ model.coef_[0] > 0).mean()))
        tcav = np.array(tcav)
        return {"accuracy": float(np.mean(accuracy)), "tcav_mean": float(tcav.mean()), "tcav_min": float(tcav.min()),
                "runs": runs, "runs_at_least_0.99": int((tcav >= 0.99).sum()), "runs_at_most_0.01": int((tcav <= 0.01).sum())}

    # TCAV gives a direction, not a size, so the scores themselves are compared as well.
    test_rows = raw.loc[ids["test"]]
    late_test = test_rows[["PAY_0", "PAY_2", "PAY_3", "PAY_4"]].gt(0).sum(axis=1).to_numpy()
    score = predictor.predict_proba(test_rows[list(RAW_FEATURES)])[:, 1]
    by_lateness = {name: {"n": int(m.sum()), "mean_score": float(score[m].mean()), "default_rate": float(test_rows[TARGET].to_numpy()[m].mean())}
                   for name, m in (("none", late_test == 0), ("one_or_two", np.isin(late_test, (1, 2))), ("three_or_more", late_test >= 3))}
    return {"by_lateness": by_lateness, "persistent_vs_occasional": test("three_or_more", "one_or_two"), "occasional_vs_none": test("one_or_two", "none"),
            "random": test("all", "all", 1000)}


def layers():
    """The main test at the first hidden layer as well as the second."""
    raw, ids, predictor = load_experiment()
    network, out = predictor.model.network, {}
    encoded = {n: torch.from_numpy(predictor.transform(raw.loc[ids[n], list(RAW_FEATURES)])) for n in ("train", "test")}
    flagged = torch.from_numpy(predictor.predict(raw.loc[ids["test"], list(RAW_FEATURES)]).astype(bool))
    late = raw.loc[ids["train"], ["PAY_0", "PAY_2", "PAY_3", "PAY_4"]].gt(0).sum(axis=1).to_numpy() >= 3
    for name, cut in (("first_128", 3), ("second_64", 7)):
        with torch.no_grad():
            train, test = network[:cut](encoded["train"]).numpy(), network[:cut](encoded["test"])
        point = test[flagged].requires_grad_(True)
        gradient = torch.autograd.grad(network[cut:](point).sum(), point)[0].numpy()
        runs = []
        for seed in range(50):
            rng = np.random.default_rng(seed)
            rows = np.r_[rng.choice(np.flatnonzero(late), 300, replace=False), rng.choice(np.flatnonzero(~late), 300, replace=False)]
            label = np.r_[np.ones(300), np.zeros(300)]
            fx, hx, fy, hy = train_test_split(train[rows], label, test_size=0.33, stratify=label, random_state=seed)
            model = LogisticRegression(C=0.01, max_iter=2000).fit(fx, fy)
            runs.append((model.score(hx, hy), float((gradient @ model.coef_[0] > 0).mean())))
        runs = np.array(runs)
        out[name] = {"accuracy": float(runs[:, 0].mean()), "tcav_mean": float(runs[:, 1].mean()), "tcav_min": float(runs[:, 1].min())}
    return out


def main():
    torch.set_num_threads(2)
    for name, test in (("tcav", persistent_arrears), ("check_concept", comparison_groups), ("check_layers", layers)):
        result = test()
        write_json(RESULTS / f"{name}.json", result)
        print(name, result)


if __name__ == "__main__":
    main()
