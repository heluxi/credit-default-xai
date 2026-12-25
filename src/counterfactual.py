"""Counterfactuals with DiCE (random search, independent draws per field). Run with python -m src.counterfactual.

Each payment is checked against the statement it settles: PAY_AMT1 (paid in September) settles BILL_AMT2
(August statement) and PAY_AMT2 settles BILL_AMT3. Suggested status codes must be defined by UCI.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import dice_ml
import numpy as np
import pandas as pd
import torch
from dice_ml.explainer_interfaces.dice_random import DiceRandom
from raiutils.exceptions import UserConfigValidationException

from src.common import RESULTS, load_experiment, write_json
from src.credit_model import CATEGORICAL, NUMERICAL, RAW_FEATURES, TARGET

SAMPLE_SIZE, CANDIDATES_PER_QUERY = 1500, 40
SCENARIOS = {
    "A": ("PAY_0", "PAY_AMT1", "BILL_AMT1"),
    "B": ("PAY_0", "PAY_2", "PAY_AMT1", "PAY_AMT2"),
}
SEEDS = {"credit_limit": 6400, "statement_guided": 7400}
SETTLES = (("PAY_0", "PAY_AMT1", "BILL_AMT2"), ("PAY_2", "PAY_AMT2", "BILL_AMT3"))
CODE_SETS = {"documented": (-1, 1, 2, 3, 4, 5, 6, 7, 8), "all_observed": (-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8)}


class RawDiceModel:
    def __init__(self, predictor):
        self.predictor = predictor

    def predict_proba(self, inputs):
        ordered = inputs.loc[:, list(RAW_FEATURES)].apply(pd.to_numeric)
        return self.predictor.predict_proba(ordered).astype(np.float64)

    def predict(self, inputs):
        return (self.predict_proba(inputs)[:, 1] >= self.predictor.threshold).astype(int)


class IndependentDice(DiceRandom):
    """DiCE random search with independent draws for every field.

    dice-ml 0.12 restarts the generator with the same seed for each field, so two fields with the same range
    receive the same values (for example equal payments in both months). Here one generator serves all fields.
    """

    def get_samples(self, fixed_features_values, feature_range, sampling_random_seed, sampling_size):
        rng = np.random.default_rng(sampling_random_seed)
        samples = {}
        for field in self.data_interface.feature_names:
            if field in fixed_features_values:
                samples[field] = [fixed_features_values[field]] * sampling_size
            elif field in self.data_interface.continuous_feature_names:
                low, high = feature_range[field]
                samples[field] = rng.integers(low, high + 1, sampling_size).astype(float).tolist()
            else:
                samples[field] = [feature_range[field][i] for i in rng.integers(0, len(feature_range[field]), sampling_size)]
        # DiCE uses the global generator to choose which fields to change.
        np.random.seed(sampling_random_seed)
        return pd.DataFrame(samples)


def generate(explainer, point, fields, permitted, threshold, seed):
    # DiCE represents nominal codes as strings when it samples them.
    point = point.astype(dict.fromkeys(CATEGORICAL, str))
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        try:
            result = explainer.generate_counterfactuals(
                point, total_CFs=CANDIDATES_PER_QUERY, desired_class=0,
                features_to_vary=list(fields), permitted_range=permitted,
                stopping_threshold=threshold, posthoc_sparsity_param=0,
                sample_size=SAMPLE_SIZE, random_seed=seed, verbose=False,
            )
        except UserConfigValidationException as error:
            if "No counterfactuals found for any of the query points" not in str(error):
                raise
            return pd.DataFrame(columns=RAW_FEATURES)
    candidates = result.cf_examples_list[0].final_cfs_df
    if candidates is None:
        return pd.DataFrame(columns=RAW_FEATURES)
    return candidates.loc[:, list(RAW_FEATURES)].apply(pd.to_numeric)


def periods(scenario):
    return SETTLES[:1] if scenario == "A" else SETTLES


def payment_cap(original, payment, bill):
    """A proposed payment may reach the settled statement. An existing higher payment may stay."""
    return max(int(original[bill]), int(original[payment]), 0)


def ranges_for(original, scenario, codes, levels):
    limit = int(original.LIMIT_BAL)
    wide = {}
    for status, payment, bill in periods(scenario):
        current = int(original[status])
        wide[status] = [str(c) for c in levels[status]
                        if c == current or (current > 0 and c < current and c in CODE_SETS[codes])]
        wide[payment] = [0, limit]
    if scenario == "A":
        wide["BILL_AMT1"] = [0, max(int(original.BILL_AMT1), limit)]
    guided = dict(wide)
    for _, payment, bill in periods(scenario):
        guided[payment] = [0, min(limit, payment_cap(original, payment, bill))]
    if scenario == "A":
        held = max(int(original.BILL_AMT1), 0)
        guided["BILL_AMT1"] = [held, held]
    return wide, guided


def assess(found, original, scenario, ranges, predictor, source):
    if found.empty:
        return pd.DataFrame()
    found = found.astype("int64").drop_duplicates().reset_index(drop=True)
    changed = found.ne(original, axis=1)
    if changed.drop(columns=list(SCENARIOS[scenario])).to_numpy().any():
        raise ValueError("DiCE altered a locked field.")
    in_range = pd.Series(True, index=found.index)
    for field, bounds in ranges.items():
        legal = found[field].isin([int(b) for b in bounds]) if field in CATEGORICAL else found[field].between(*bounds)
        in_range &= legal
    accounting = pd.Series(True, index=found.index)
    statement = pd.Series(True, index=found.index)
    for status, payment, bill in periods(scenario):
        accounting &= ~(found[status].eq(-1) & found[payment].eq(0) & (original[bill] > 0)) & found[payment].ge(0)
        statement &= found[payment].le(payment_cap(original, payment, bill))
    if original.BILL_AMT1 <= 0:
        statement &= found.BILL_AMT1.le(0)
    out = found.assign(score_after=predictor.predict_proba(found)[:, 1].astype(float), source=source,
                       n_changed_fields=changed.sum(axis=1), accounting_pass=accounting, statement_pass=statement)
    spans = {f: max(1, ranges[f][1] - ranges[f][0]) for f in ranges if f not in CATEGORICAL}
    out["distance"] = sum(changed[f].astype(float) if f in CATEGORICAL
                          else (found[f] - original[f]).abs() / spans[f] for f in ranges)
    return out.loc[in_range & out.score_after.lt(predictor.threshold) & out.n_changed_fields.gt(0)]


class Search:
    """DiCE set up on the training customers, with the two passes used in the report."""

    def __init__(self):
        raw, ids, self.predictor = load_experiment()
        self.x = raw.loc[:, list(RAW_FEATURES)]
        data = raw.loc[ids["train"], [*RAW_FEATURES, TARGET]].astype("int64")
        self.levels = {f: sorted(data[f].unique()) for f in ("PAY_0", "PAY_2")}
        self.explainer = IndependentDice(
            dice_ml.Data(dataframe=data, continuous_features=list(NUMERICAL), outcome_name=TARGET,
                         continuous_features_precision=dict.fromkeys(NUMERICAL, 0)),
            dice_ml.Model(model=RawDiceModel(self.predictor), backend="sklearn"))
        self.cutoff = float(np.nextafter(np.float32(self.predictor.threshold), np.float32(-np.inf)))

    def account(self, account, scenario, codes="documented", number=0):
        """All flips found for one customer. number is the position in the query list and sets the seed."""
        point = self.x.loc[[account]]
        original = point.iloc[0]
        wide, guided = ranges_for(original, scenario, codes, self.levels)
        rows = []
        for source, ranges in (("credit_limit", wide), ("statement_guided", guided)):
            found = generate(self.explainer, point, SCENARIOS[scenario], ranges, self.cutoff, SEEDS[source] + number)
            kept = assess(found, original, scenario, ranges, self.predictor, source)
            if len(kept):
                # Distances share the wide scale so both passes are comparable.
                spans = {f: max(1, wide[f][1] - wide[f][0]) for f in wide if f not in CATEGORICAL}
                rows.append(kept.assign(distance=sum(
                    kept[f].ne(original[f]).astype(float) if f in CATEGORICAL
                    else (kept[f] - original[f]).abs() / spans[f] for f in wide)))
        return pd.concat(rows) if rows else pd.DataFrame()


def shard(job):
    scenario, codes, part, parts = job
    torch.set_num_threads(2)
    search = Search()
    queries = pd.read_csv(RESULTS / "counterfactual_queries.csv", float_precision="round_trip")
    rows = []
    for number, query in enumerate(queries.itertuples(index=False)):
        if number % parts == part:
            kept = search.account(query.ID, scenario, codes, number)
            if len(kept):
                rows.append(kept.assign(scenario=scenario, codes=codes, ID=query.ID,
                                        actual_default=query.actual_default, score_before=query.score))
    return pd.concat(rows) if rows else pd.DataFrame()


def fixed_bill_minimum(account):
    """Exhaustive Scenario A check at the recorded September bill."""
    raw, _, predictor = load_experiment()
    original = raw.loc[account, list(RAW_FEATURES)]
    best = None
    for code in [c for c in CODE_SETS["documented"] if c <= original.PAY_0]:
        payments = np.arange(0, int(original.LIMIT_BAL) + 1)
        grid = pd.DataFrame([original.to_numpy()] * len(payments), columns=list(RAW_FEATURES))
        grid["PAY_0"], grid["PAY_AMT1"] = code, payments
        scores = predictor.predict_proba(grid)[:, 1]
        k = int(scores.argmin())
        if best is None or scores[k] < best["score"]:
            best = {"ID": account, "PAY_0": int(code), "PAY_AMT1": int(payments[k]), "score": float(scores[k])}
    return best


def main():
    parts = 3
    jobs = [(s, c, p, parts) for c in CODE_SETS for s in SCENARIOS for p in range(parts)]
    with ProcessPoolExecutor(3) as pool:
        frames = list(pool.map(shard, jobs))
        scan = pool.submit(fixed_bill_minimum, 9191).result()
    flips = pd.concat(frames, ignore_index=True)
    keys = ["codes", "scenario", "ID", *RAW_FEATURES]
    flips = flips.drop_duplicates(keys).sort_values(["codes", "scenario", "ID", "score_after"], kind="stable")
    queries = len(pd.read_csv(RESULTS / "counterfactual_queries.csv"))
    summary = []
    for codes in CODE_SETS:
        for scenario in SCENARIOS:
            pool_rows = flips.loc[flips.codes.eq(codes) & flips.scenario.eq(scenario)]
            stages = (("Per-account ranges", pool_rows),
                      ("Accounting rule", pool_rows.loc[pool_rows.accounting_pass]),
                      ("Settled-statement cap", pool_rows.loc[pool_rows.accounting_pass & pool_rows.statement_pass]))
            for stage, rows in stages:
                nearest = rows.sort_values(["n_changed_fields", "distance"]).groupby("ID").head(1)
                summary.append({"codes": codes, "scenario": scenario, "stage": stage, "n_queries": queries,
                                "n_covered": rows.ID.nunique(), "n_flips": len(rows),
                                "mean_changed_fields": rows.n_changed_fields.mean(),
                                "mean_fields_simplest": nearest.n_changed_fields.mean(),
                                "median_distance_simplest": nearest.distance.median()})
    summary = pd.DataFrame(summary)
    print(summary.to_string(), "\n", scan)
    final = flips.loc[flips.codes.eq("documented") & flips.accounting_pass & flips.statement_pass]
    cases = final.loc[final.ID.isin([9191, 25779])].sort_values(["ID", "scenario", "n_changed_fields", "distance"])
    show = ["ID", "scenario", "PAY_0", "PAY_2", "PAY_AMT1", "PAY_AMT2", "BILL_AMT1", "score_before", "score_after",
            "n_changed_fields", "distance"]
    print(cases.groupby(["ID", "scenario"]).head(3)[show].to_string())
    flips.to_csv(RESULTS / "counterfactual_flips.csv", index=False)
    summary.to_csv(RESULTS / "counterfactual_summary.csv", index=False)
    cases.to_csv(RESULTS / "counterfactual_cases.csv", index=False)
    write_json(RESULTS / "counterfactual_metadata.json", {
        "queries": "results/counterfactual_queries.csv", "seeds": SEEDS,
        "payment_settles": {p: b for _, p, b in SETTLES}, "code_sets": CODE_SETS, "fixed_bill_minimum": scan})


if __name__ == "__main__":
    main()
