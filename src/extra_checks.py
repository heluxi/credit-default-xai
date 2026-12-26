"""Extra checks quoted in the report. The saved model and earlier results are only read.

Run with python -m src.extra_checks, or name single parts: records, drift, tuning, proxies, groups, search,
keep_six, zero_baseline. Each part writes results/check_<part>.json.
"""

import itertools
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src import attribution as a
from src.common import RESULTS, load_experiment, write_json
from src.counterfactual import CODE_SETS, SCENARIOS, payment_cap, periods
from src.credit_model import PAY_STATUS, RAW_FEATURES, TARGET, tensor_probabilities

PAY = list(PAY_STATUS)


def records():
    raw, ids, predictor = load_experiment()
    test = raw.loc[ids["test"]]

    def score(frame):
        return predictor.predict_proba(frame[list(RAW_FEATURES)])[:, 1]

    test_score = pd.Series(score(test), index=test.index)
    flagged, y = test_score.ge(predictor.threshold), test[TARGET].eq(1)
    # Record check: "paid duly" with nothing paid on an open August bill, or late with nothing owed in August.
    unpaid = test.PAY_0.eq(-1) & test.PAY_AMT1.eq(0) & test.BILL_AMT2.gt(0)
    nothing_owed = test.PAY_0.gt(0) & test.BILL_AMT2.le(0)
    out = {"flags": int(flagged.sum()), "flags_paid_duly_unpaid": int((flagged & unpaid).sum()),
           "flags_late_nothing_owed": int((flagged & nothing_owed).sum()),
           "flags_held": int((flagged & (unpaid | nothing_owed)).sum()),
           "default_rate_held": float(y[flagged & (unpaid | nothing_owed)].mean()),
           "held_9191": bool((unpaid | nothing_owed)[9191]), "held_25779": bool((unpaid | nothing_owed)[25779])}
    missed = test.PAY_0[y & ~flagged]
    out["missed"] = {"all": len(missed), "no_late_code": int(missed.le(0).sum()), "undefined_code": int(missed.isin([-2, 0]).sum())}
    # The 100 customers of the counterfactual search: after the record check, and without the two hand-picked cases.
    queries = pd.read_csv(RESULTS / "counterfactual_queries.csv").ID
    picked = set(pd.read_csv(RESULTS / "local_cases.csv").ID)
    held = set(queries[(unpaid | nothing_owed)[queries].to_numpy()])
    flips = pd.read_csv(RESULTS / "counterfactual_flips.csv", usecols=["codes", "scenario", "ID", "accounting_pass", "statement_pass"])
    flips = flips[flips.codes.eq("documented") & flips.accounting_pass & flips.statement_pass]
    out["coverage"] = {"held": len(held), "passed": len(queries) - len(held), "random": len(queries) - len(picked)}
    for scenario in "AB":
        found = set(flips.ID[flips.scenario.eq(scenario)])
        out["coverage"][scenario] = {"held": len(found & held), "passed": len(found - held), "random": len(found - picked)}
    # Test customers whose 23 fields also occur in the training data.
    profile = raw[list(RAW_FEATURES)].astype(str).agg("|".join, axis=1)
    copies = profile[test.index].isin(set(profile[ids["train"]]))
    out["copies"] = {"n": int(copies.sum()), "roc_auc": [float(roc_auc_score(y[k], test_score[k])) for k in (y.index, ~copies)],
                     "f1": [float(f1_score(y[k], flagged[k])) for k in (y.index, ~copies)]}
    late_one = raw.PAY_0.eq(1)
    out["one_month_late_all"], out["one_month_late_nothing_owed"] = int(late_one.sum()), int((late_one & raw.BILL_AMT2.le(0)).sum())
    out["rank_9191"] = int(test_score.gt(test_score[9191]).sum() + 1)
    zero = test.PAY_0.eq(0)
    for name, group in (("code_0", zero), ("other_codes", ~zero)):
        out[f"defaulters_{name}"], out[f"missed_{name}"] = int((y & group).sum()), int((y & group & ~flagged).sum())
    out["unflagged_share_code_0"] = float(zero[~flagged].mean())
    # Account 9191: one month against two, and every single status code on its own.
    row = raw.loc[[9191]]
    shown = pd.read_csv(RESULTS / "counterfactual_display.csv")
    first = shown.loc[shown.ID.eq(9191) & shown.scenario.eq("B") & shown.cf.eq(1)].iloc[0]
    september, august = ({f: int(first[f]) for f in pair} for pair in (("PAY_0", "PAY_AMT1"), ("PAY_2", "PAY_AMT2")))
    s = {"original": row, "september": row.assign(**september), "august": row.assign(**august), "both": row.assign(**september, **august)}
    out["interaction_9191"] = {k: float(score(v)[0]) for k, v in s.items()}
    out["interaction_9191_log_odds"] = {k: float(np.log(p / (1 - p))) for k, p in out["interaction_9191"].items()}
    out["lowest_after_one_code_9191"] = min(float(score(row.assign(**{f: c}))[0]) for f in PAY for c in (-2, -1, 0, 1))
    gaps = pd.read_csv(RESULTS / "fairness_gaps.csv")
    z = gaps.gap_pp.abs() / ((gaps.high_pp - gaps.low_pp) / (2 * norm.ppf(0.975)))
    gaps["p"] = 2 * norm.sf(z)
    gaps["p_bonferroni"] = (gaps.p * len(gaps)).clip(upper=1)
    out["fairness_p"] = gaps[["attribute", "metric", "p", "p_bonferroni"]].to_dict("records")
    sample = pd.read_csv(RESULTS / "explained_sample.csv").ID
    shap_values = pd.read_csv(RESULTS / "shap_attributions_23.csv", index_col="ID").loc[sample, list(RAW_FEATURES)]
    size = np.sort(shap_values.abs().to_numpy(), axis=1)[:, ::-1]
    out["top6_share_median"] = float(np.median(size[:, :6].sum(axis=1) / size.sum(axis=1)))
    married = raw.loc[shap_values.index, "MARRIAGE"]
    out["marriage_mean_shap"] = {int(c): float(shap_values.MARRIAGE[married.eq(c)].mean()) for c in (1, 2)}
    return out


def drift():
    """A fault that writes status -2 as 0: does the global SHAP ranking notice?"""
    sample = pd.read_csv(RESULTS / "explained_sample.csv").ID
    saved = pd.read_csv(RESULTS / "shap_attributions_23.csv", index_col="ID").loc[sample, a.ORDER]
    space = a.Space()
    raw, ids, predictor = load_experiment()
    test = raw.loc[ids["test"], list(RAW_FEATURES)]
    broken = test.assign(**{f: test[f].replace(-2, 0) for f in PAY})
    before, after = predictor.predict(test), predictor.predict(broken)
    rows = space.fields(broken.loc[saved.index]) - space.reference
    with ProcessPoolExecutor(a.WORKERS, initializer=a.start_worker) as pool:
        start = time.perf_counter()
        jobs = [(c, a.BACKGROUND_SEED, a.COALITION_SEED, a.SHAP_SAMPLES) for c in np.array_split(rows, 12)]
        values = np.vstack([r[0] for r in pool.map(a.kernel_chunk, jobs)])
        seconds = time.perf_counter() - start
        clean = []
        for seed in range(6):
            sample = space.shifted(pd.Series(ids["test"]).sample(200, random_state=seed))
            jobs = [(c, a.BACKGROUND_SEED) for c in np.array_split(sample, 12)]
            clean.append(np.abs(np.vstack([r[0] for r in pool.map(a.ig_chunk, jobs)])).mean(axis=0))
    old, new = saved.abs().mean().to_numpy(), np.abs(values).mean(axis=0)
    pairs = [spearmanr(clean[i], clean[j])[0] for i in range(6) for j in range(i)]
    shares = pd.DataFrame({f: raw[f].value_counts(normalize=True) for f in PAY}).fillna(0)
    return {"accounts": len(rows), "largest_month_to_month_share_move": float(shares.diff(axis=1).abs().max().max()),
            "rank_correlation": float(spearmanr(old, new)[0]),
            "top3_before": [a.ORDER[i] for i in np.argsort(-old)[:3]], "top3_after": [a.ORDER[i] for i in np.argsort(-new)[:3]],
            "clean_sample_correlation_ig": [float(min(pairs)), float(max(pairs))],
            "decisions_changed": int((before != after).sum()), "decisions": len(test),
            "flag_rate": [float(np.mean(before)), float(np.mean(after))],
            "share_minus2_september": float(test.PAY_0.eq(-2).mean()),
            "share_minus2_by_month_all": {f: float(raw[f].eq(-2).mean()) for f in PAY},
            "seconds_per_account_wall": seconds / len(rows), "workers": a.WORKERS}


def proxies():
    """Can the other 20 fields still tell sex, age group and marital status apart? (test ROC-AUC, 0.5 = no)"""
    raw, ids, _ = load_experiment()
    fields = [f for f in RAW_FEATURES if f not in ("SEX", "AGE", "MARRIAGE")]
    train, test = raw.loc[ids["train"]], raw.loc[ids["test"]]
    out = {}
    for name, use, label in (("male_vs_female", lambda d: d.SEX.isin([1, 2]), lambda d: d.SEX.eq(1)),
                             ("age_30_39_vs_under_30", lambda d: d.AGE.lt(40), lambda d: d.AGE.ge(30)),
                             ("married_vs_single", lambda d: d.MARRIAGE.isin([1, 2]), lambda d: d.MARRIAGE.eq(1))):
        a, b = train[use(train)], test[use(test)]
        model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, random_state=42).fit(a[fields], label(a))
        out[name] = float(roc_auc_score(label(b), model.predict_proba(b[fields])[:, 1]))
    return out


def tuning():
    """Six settings, compared on validation data only. No model is kept."""
    raw, ids, predictor = load_experiment()
    x = {n: predictor.transform(raw.loc[ids[n], list(RAW_FEATURES)]) for n in ("train", "validation")}
    y = {n: raw.loc[ids[n], TARGET].to_numpy() for n in x}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tx, ty = torch.as_tensor(x["train"], device=device), torch.as_tensor(y["train"], device=device, dtype=torch.float32)
    vx, rows = torch.as_tensor(x["validation"], device=device), []
    nn = torch.nn
    for sizes in ((64, 32, 16), (128, 64, 32), (256, 128, 64)):
        for lr in (0.001, 0.0003):
            torch.manual_seed(42)
            a, b, c = sizes
            net = nn.Sequential(nn.Linear(95, a), nn.BatchNorm1d(a), nn.ReLU(), nn.Dropout(0.25), nn.Linear(a, b), nn.BatchNorm1d(b),
                                nn.ReLU(), nn.Dropout(0.20), nn.Linear(b, c), nn.ReLU(), nn.Linear(c, 1)).to(device)
            optimizer, loss = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0001), nn.BCEWithLogitsLoss()
            plan = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4, min_lr=0.00001)
            best, best_epoch = -1.0, 0
            for epoch in range(1, 81):
                net.train()
                for batch in torch.randperm(len(tx), device=device).split(256):
                    optimizer.zero_grad(set_to_none=True)
                    loss(net(tx[batch]).squeeze(1), ty[batch]).backward()
                    optimizer.step()
                net.eval()
                with torch.inference_mode():
                    ap = average_precision_score(y["validation"], net(vx).squeeze(1).cpu().numpy())
                if ap > best:
                    best, best_epoch = float(ap), epoch
                plan.step(ap)
                if epoch - best_epoch >= 12:
                    break
            rows.append({"layers": list(sizes), "learning_rate": lr, "validation_ap": best, "epoch": best_epoch})
    values = [r["validation_ap"] for r in rows]
    return {"device": str(device), "runs": rows, "min": min(values), "max": max(values)}


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(middle - half), float(middle + half)]


def groups():
    """Scores of customers with code 0, equal review quota, default rates by sex, and shares of the status codes."""
    raw, ids, predictor = load_experiment()
    test = raw.loc[ids["test"]]
    y = test[TARGET].to_numpy()
    s = predictor.predict_proba(test[list(RAW_FEATURES)])[:, 1].astype(float)
    flagged, out = s >= predictor.threshold, {}
    rng = np.random.default_rng(42)
    for name, g in (("code_0", test.PAY_0.eq(0).to_numpy()), ("other_codes", test.PAY_0.ne(0).to_numpy())):
        gy, gs, gf = y[g], s[g], flagged[g]
        draws = [(gs[i].mean() - gy[i].mean()) for i in (rng.integers(0, len(gy), len(gy)) for _ in range(2000))]
        out[name] = {"n": int(g.sum()), "mean_score": float(gs.mean()), "default_rate": float(gy.mean()),
                     "score_minus_rate_95": [float(v) for v in np.percentile(draws, [2.5, 97.5])],
                     "missed_share": float((~gf[gy == 1]).mean()),
                     # What a perfectly calibrated model with these same scores would miss.
                     "missed_share_expected_if_calibrated": float(gs[~gf].sum() / gs.sum()),
                     "roc_auc": float(roc_auc_score(gy, gs))}
        table = pd.DataFrame({"s": gs, "y": gy}).groupby(pd.qcut(gs, 5, labels=False)).mean()
        out[name]["fifths"] = table.round(4).to_numpy().tolist()
    ebm = pd.read_csv(RESULTS / "ebm_test_predictions.csv").set_index("ID").loc[ids["test"], "score"].to_numpy()
    top = int(flagged.sum())
    out["same_quota"] = {"reviews": top}
    for name, v in (("mlp", s), ("ebm", ebm)):
        chosen = np.argsort(-v, kind="stable")[:top]
        out["same_quota"][name] = {"caught": int(y[chosen].sum()), "recall": float(y[chosen].sum() / y.sum()), "precision": float(y[chosen].mean())}
    out["base_rate"] = {"men": float(y[test.SEX.eq(1)].mean()), "women": float(y[test.SEX.eq(2)].mean())}
    out["codes"] = {str(c): {"n": int(len(d)), "nothing_owed_august": float(d.BILL_AMT2.le(0).mean()),
                             "paid_part_of_august_bill": float((d.PAY_AMT1.gt(0) & d.PAY_AMT1.lt(d.BILL_AMT2)).mean()),
                             "paid_at_least_august_bill": float((d.BILL_AMT2.gt(0) & d.PAY_AMT1.ge(d.BILL_AMT2)).mean())}
                    for c, d in raw.groupby("PAY_0") if c in (-2, -1, 0)}
    out["share_two_or_worse"] = {f: float(raw[f].ge(2).mean()) for f in PAY}
    row, tries = raw.loc[[24664]], {}
    for c in range(-2, 9):
        tries[c] = float(predictor.predict_proba(row.assign(PAY_0=c)[list(RAW_FEATURES)])[0, 1])
    out["account_24664_by_september_code"] = tries
    out["threshold"] = float(predictor.threshold)
    coverage = pd.read_csv(RESULTS / "counterfactual_summary.csv")
    coverage = coverage[coverage.codes.eq("documented") & coverage.stage.eq("Settled-statement cap")].set_index("scenario")
    out["coverage_wilson_95"] = {s: wilson(int(r.n_covered), int(r.n_queries)) for s, r in coverage.iterrows()}
    return out


def search():
    """Grid search over the permitted edits.

    Did the random search in DiCE miss customers? How often would a random choice of fields agree with SHAP?
    How much of Scenario A needs a change to the September statement, which Scenario B keeps fixed?
    """
    raw, _, predictor = load_experiment()
    x = raw[list(RAW_FEATURES)]
    queries = pd.read_csv(RESULTS / "counterfactual_queries.csv").ID
    flips = pd.read_csv(RESULTS / "counterfactual_flips.csv")
    flips = flips[flips.codes.eq("documented") & flips.accounting_pass & flips.statement_pass]
    shap_values = pd.read_csv(RESULTS / "shap_queries_23.csv", index_col="ID")
    out = {}
    for scenario in "AB":
        found, best, fixed, choices = set(flips.ID[flips.scenario.eq(scenario)]), {}, set(), {}
        for account in queries:
            o = x.loc[account]
            axes = []
            for status, payment, bill in periods(scenario):
                codes = [c for c in range(-2, 9) if c == o[status] or (o[status] > 0 and c < o[status] and c in CODE_SETS["documented"])]
                top = min(int(o.LIMIT_BAL), payment_cap(o, payment, bill)) if payment_cap(o, payment, bill) else 0
                axes += [(status, codes), (payment, sorted({*np.linspace(0, top, 61).astype(int), min(int(o[payment]), top)}))]
            if scenario == "A":
                top = max(int(o.BILL_AMT1), int(o.LIMIT_BAL)) if o.BILL_AMT1 > 0 else 0
                axes.append(("BILL_AMT1", sorted({*np.linspace(0, top, 61).astype(int), max(int(o.BILL_AMT1), 0), int(o.BILL_AMT1)})))
            grid = np.meshgrid(*[v for _, v in axes], indexing="ij")
            columns = {f: g.ravel() for (f, _), g in zip(axes, grid)}
            keep = np.ones(grid[0].size, bool)
            for status, payment, bill in periods(scenario):
                keep &= ~((columns[status] == -1) & (columns[payment] == 0) & (o[bill] > 0))
            columns = {f: v[keep] for f, v in columns.items()}
            base = predictor.transform(x.loc[[account]])[0]
            names = list(predictor.feature_names_out_)
            matrix = np.repeat(base[None], keep.sum(), axis=0)
            scaler = predictor.preprocessor.named_steps["columns"].named_transformers_["num"]
            order = list(scaler.feature_names_in_)
            for f, v in columns.items():
                if f in order:
                    k = order.index(f)
                    matrix[:, names.index(f)] = (v - scaler.mean_[k]) / scaler.scale_[k]
                else:
                    for c in range(-2, 10):
                        matrix[:, names.index(f"{f}_{c}")] = v == c
            with torch.inference_mode():
                score = np.concatenate([torch.sigmoid(predictor.model(torch.from_numpy(part))).numpy()
                                        for part in np.array_split(matrix, max(1, len(matrix) // 50000))])
            best[account] = float(score.min())
            # One bit per changed field, so every combination of fields has its own number.
            fields = SCENARIOS[scenario]
            pattern = sum((columns[f] != o[f]).astype(int) << i for i, f in enumerate(fields))
            choices[account] = set(pattern) - {0}, set(pattern[score < predictor.threshold]) - {0}
            if scenario == "A" and (score[columns["BILL_AMT1"] == o.BILL_AMT1] < predictor.threshold).any():
                fixed.add(account)
        possible = {a for a, v in best.items() if v < predictor.threshold}
        out[scenario] = {"dice": len(found), "grid": len(possible), "grid_only": sorted(int(a) for a in possible - found),
                         "dice_only": sorted(int(a) for a in found - possible),
                         "either": len(possible | found), "best_score_without_flip_min": min(v for a, v in best.items() if a not in possible | found)}
        if scenario == "A":
            out[scenario]["grid_statement_fixed"] = len(fixed)
        out[scenario]["agreement"] = agreement(flips[flips.scenario.eq(scenario)], x, shap_values, choices, SCENARIOS[scenario])
    return out


def agreement(flips, x, shap_values, choices, fields):
    """Does the simplest flip change the editable field with the highest SHAP value more often than chance?

    Chance is the same number of fields drawn from all fields, from the permitted combinations,
    or from the combinations that can clear the flag.
    """
    simplest = flips.sort_values(["n_changed_fields", "distance", "score_after"]).groupby("ID").head(1).set_index("ID")
    rows = []
    for account, row in simplest.iterrows():
        top = 1 << int(shap_values.loc[account, list(fields)].to_numpy().argmax())
        own = sum(int(row[f] != x.at[account, f]) << i for i, f in enumerate(fields))
        size = own.bit_count()
        every = [sum(1 << i for i in c) for c in itertools.combinations(range(len(fields)), size)]
        permitted, able = ([p for p in every if p in group or p == own] for group in choices[account])
        rows.append([bool(own & top), *(np.mean([bool(p & top) for p in g]) for g in (every, permitted, able)), len(permitted) == 1, len(able) == 1])
    rows = np.array(rows, float)
    gain, rng = rows[:, 0] - rows[:, 2], np.random.default_rng(42)
    draws = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(5000)]
    names = ("observed", "chance_all_fields", "chance_permitted", "chance_able_to_clear")
    return {**{n: float(v) for n, v in zip(names, rows.mean(axis=0))}, "gain_over_permitted_95": [float(v) for v in np.percentile(draws, [2.5, 97.5])],
            "one_permitted_combination": int(rows[:, 4].sum()), "one_able_combination": int(rows[:, 5].sum()), "accounts": len(rows)}


def keep_six():
    """Keep six fields, set the rest to the typical customer: how far is the score from the real one, in size?"""
    space = a.Space()
    sample = pd.read_csv(RESULTS / "explained_sample.csv").ID
    x = space.shifted(sample)
    full = space.positive(x)
    out = {"accounts": len(x), "fields_kept": 6}

    def gap(order):
        kept = np.zeros_like(x)
        rows = np.arange(len(x))[:, None]
        kept[rows, order[:, :6]] = x[rows, order[:, :6]]
        return full - space.positive(kept)

    for method, file in (("shap", "shap_attributions_23.csv"), ("ig", "ig_attributions_23.csv")):
        v = pd.read_csv(RESULTS / file, index_col="ID").loc[sample, a.ORDER].to_numpy()
        for name, order in (("largest_positive", np.argsort(-v, axis=1)), ("largest_absolute", np.argsort(-np.abs(v), axis=1))):
            d = gap(order)
            out[f"{method}_{name}"] = {"mean_signed": float(d.mean()), "mean_size": float(np.abs(d).mean())}
    draws = [gap(np.argsort(np.random.default_rng(s).random(x.shape), axis=1)) for s in range(50)]
    out["random"] = {"mean_signed": float(np.mean(draws)), "mean_size": float(np.abs(draws).mean()),
                     "mean_size_range": [float(f([np.abs(d).mean() for d in draws])) for f in (min, max)]}
    return out


def zero_baseline():
    """What an artificial all-zero customer does to the explanation of Account 25779 (exact Shapley value)."""
    raw, _, predictor = load_experiment()
    encoded = predictor.transform(raw.loc[[25779], list(RAW_FEATURES)])[0]
    # Inputs that are already zero contribute nothing, so 23 inputs remain: 2^22 coalitions without PAY_0.
    active = np.flatnonzero(encoded)
    status = [str(predictor.feature_names_out_[i]).startswith("PAY_0_") for i in active].index(True)
    others = np.delete(active, status)
    n, value = len(active), 0.0
    weight = np.array([math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)])
    for codes in np.array_split(np.arange(2 ** (n - 1)), 128):
        present = (codes[:, None] >> np.arange(n - 1)) & 1
        rows = np.zeros((len(codes), len(encoded)), dtype=np.float32)
        rows[:, others] = present * encoded[others]
        without = tensor_probabilities(predictor.model, rows, "cpu").astype(float)
        rows[:, active[status]] = encoded[active[status]]
        with_status = tensor_probabilities(predictor.model, rows, "cpu").astype(float)
        value += float((weight[present.sum(axis=1)] * (with_status - without)).sum())
    real = pd.read_csv(RESULTS / "shap_attributions_23.csv", index_col="ID").at[25779, "PAY_0"]
    return {"ID": 25779, "PAY_0_with_zero_profile": value, "PAY_0_with_real_customers": float(real)}


def main():
    torch.set_num_threads(3)
    parts = {f.__name__: f for f in (records, drift, tuning, proxies, groups, search, keep_six, zero_baseline)}
    for part in sys.argv[1:] or parts:
        result = parts[part]()
        write_json(RESULTS / f"check_{part}.json", result)
        print(part, result)


if __name__ == "__main__":
    main()
