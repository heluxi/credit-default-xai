"""Quality of the counterfactuals and their agreement with KernelSHAP. Run with python -m src.counterfactual_quality."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from src.attribution import WORKERS, Explainer, Space, frame, start_worker
from src.common import RESULTS, load_data, write_json
from src.counterfactual import SCENARIOS
from src.credit_model import CATEGORICAL, RAW_FEATURES


def pick_diverse(rows, original, fields, count=3):
    """Simplest flip first, then the flips farthest from those already chosen."""
    rows = rows.sort_values(["n_changed_fields", "distance", "score_after"])
    span = max(1, int(original.LIMIT_BAL))
    points = np.column_stack([rows[f].astype("category").cat.codes if f in CATEGORICAL else rows[f] / span for f in fields])
    chosen = [0]
    while len(chosen) < min(count, len(rows)):
        gap = np.min([np.abs(points - points[c]).sum(axis=1) for c in chosen], axis=0)
        if gap.max() <= 0:
            break
        chosen.append(int(gap.argmax()))
    distances = [np.abs(points[a] - points[b]).sum() for i, a in enumerate(chosen) for b in chosen[i + 1:]]
    return rows.iloc[chosen], float(np.mean(distances)) if distances else np.nan


def main():
    raw = load_data()[0].set_index("ID")
    x = raw.loc[:, list(RAW_FEATURES)]
    flips = pd.read_csv(RESULTS / "counterfactual_flips.csv")
    final = flips.loc[flips.codes.eq("documented") & flips.accounting_pass & flips.statement_pass]
    space = Space()
    manifest = pd.read_csv(RESULTS / "split_manifest.csv")
    train = manifest.loc[manifest.split.eq("train") & manifest.actual_default.eq(0), "ID"]
    validation = manifest.loc[manifest.split.eq("validation") & manifest.actual_default.eq(0), "ID"]
    neighbours = NearestNeighbors(n_neighbors=5).fit(space.predictor.transform(x.loc[train]))
    typical = neighbours.kneighbors(space.predictor.transform(x.loc[validation]))[0].mean(axis=1)
    limit = float(np.percentile(typical, 95))
    out, display, simplest = {"plausibility_limit": limit}, [], {}
    for scenario, fields in SCENARIOS.items():
        rows = final.loc[final.scenario.eq(scenario)]
        near = neighbours.kneighbors(space.predictor.transform(rows[list(RAW_FEATURES)].reset_index(drop=True)))[0].mean(axis=1)
        rows, diversity = rows.assign(neighbour_distance=near, plausible=near <= limit), []
        for account, group in rows.groupby("ID"):
            picks, spread = pick_diverse(group, x.loc[account], fields)
            if len(picks) == 3:
                diversity.append(spread)
            if account in (9191, 25779):
                display.append(picks.assign(cf=range(1, len(picks) + 1)))
        best = rows.sort_values(["n_changed_fields", "distance", "score_after"]).groupby("ID").head(1).set_index("ID")
        simplest[scenario] = best
        before = x.loc[best.index]
        out[scenario] = {
            "accounts": len(best), "flips": len(rows), "share_plausible": float((near <= limit).mean()),
            "accounts_with_a_plausible_flip": int(rows.loc[near <= limit].ID.nunique()),
            "median_pairwise_distance": float(np.median(diversity)), "accounts_with_three": len(diversity),
            "mean_fields_simplest": float(best.n_changed_fields.mean()),
            "single_field_accounts": int(best.n_changed_fields.eq(1).sum()),
            "median_added_payment": float(((best.PAY_AMT1 - before.PAY_AMT1).clip(lower=0)
                                           + (best.PAY_AMT2 - before.PAY_AMT2).clip(lower=0)).median()),
            "changed_share": {f: float(best[f].ne(before[f]).mean()) for f in fields},
            "fixed_fields_untouched": bool((rows.drop(columns=list(fields))[[f for f in RAW_FEATURES if f not in fields]]
                                            .to_numpy() == x.loc[rows.ID, [f for f in RAW_FEATURES if f not in fields]].to_numpy()).all()),
        }
    accounts = pd.read_csv(RESULTS / "counterfactual_queries.csv").ID.tolist()
    with ProcessPoolExecutor(WORKERS, initializer=start_worker) as pool:
        rows = torch.as_tensor(space.shifted(accounts), dtype=torch.float32)
        local = frame(Explainer("KernelSHAP", pool).explain(rows).numpy(), accounts)
    local.to_csv(RESULTS / "shap_queries_23.csv")
    for scenario, best in simplest.items():
        editable = list(SCENARIOS[scenario])
        ranked = local.loc[best.index].rank(axis=1, ascending=False)
        changed = best[list(RAW_FEATURES)].ne(x.loc[best.index]).to_numpy()
        top3 = (ranked.to_numpy() <= 3)
        lead = local.loc[best.index, editable].to_numpy().argmax(axis=1)
        out[scenario]["agreement"] = {
            "changes_a_top3_risk_field": float((changed & top3).any(axis=1).mean()),
            "changes_highest_editable_field": float(np.mean([best.iloc[i][editable[k]] != x.loc[best.index[i], editable[k]]
                                                             for i, k in enumerate(lead)])),
            "chance_highest_editable": float((best.n_changed_fields / len(editable)).mean()),
            "top3_positive_field_not_editable": float((top3 & ~np.isin(list(RAW_FEATURES), editable)).any(axis=1).mean()),
        }
    write_json(RESULTS / "counterfactual_quality.json", out)
    pd.concat(display).to_csv(RESULTS / "counterfactual_display.csv", index=False)
    print(out)
    print(pd.concat(display)[["ID", "scenario", "cf", "PAY_0", "PAY_2", "PAY_AMT1", "PAY_AMT2", "BILL_AMT1", "score_after",
                              "n_changed_fields"]].to_string())


if __name__ == "__main__":
    main()
