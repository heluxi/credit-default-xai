"""Fit the Explainable Boosting Machine on the same split as the MLP. Run with python -m src.train_ebm."""

from importlib.metadata import version

import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier

from src.common import RESULTS, SEED, choose_thresholds, evaluation, load_data, write_json
from src.credit_model import CATEGORICAL, RAW_FEATURES, TARGET, canonicalize


def export_terms(model):
    importance = pd.DataFrame({
        "term": model.term_names_,
        "mean_absolute_term_contribution": model.term_importances(),
    }).sort_values("mean_absolute_term_contribution", ascending=False)
    importance.to_csv(RESULTS / "ebm_term_importance.csv", index=False, float_format="%.12g")

    feature_index = RAW_FEATURES.index("PAY_0")
    term_index = model.term_features_.index((feature_index,))
    categories = model.bins_[feature_index][0]
    codes = sorted((int(code), index) for code, index in categories.items())
    shapes = pd.DataFrame([
        {
            "PAY_0": code,
            "term_log_odds_contribution": model.term_scores_[term_index][index],
            "training_bin_weight": model.bin_weights_[term_index][index],
        }
        for code, index in codes
    ])
    shapes.to_csv(RESULTS / "ebm_pay0_shape.csv", index=False, float_format="%.12g")


def main():
    raw, digest = load_data()
    x = canonicalize(raw.loc[:, list(RAW_FEATURES)])
    labels = raw[TARGET].to_numpy()
    manifest = pd.read_csv(RESULTS / "split_manifest.csv")
    indices = {
        name: manifest.loc[manifest.split.eq(name), "source_row_index"].to_numpy()
        for name in ("train", "validation", "test")
    }

    settings = {
        "interactions": 5, "max_bins": 128, "max_interaction_bins": 32,
        "outer_bags": 8, "max_rounds": 5000, "n_jobs": 2, "random_state": SEED,
    }
    model = ExplainableBoostingClassifier(
        feature_types=["nominal" if name in CATEGORICAL else "continuous" for name in RAW_FEATURES],
        **settings,
    )
    train, validation, test = (indices[name] for name in ("train", "validation", "test"))
    model.fit(x.iloc[train], labels[train])
    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected EBM class order.")
    val_scores = model.predict_proba(x.iloc[validation])[:, 1]
    thresholds = choose_thresholds(labels[validation], val_scores)
    scores = model.predict_proba(x.iloc[test])[:, 1]
    results = {
        "dataset_sha256": digest, "interpret_core_version": version("interpret-core"),
        "settings": settings,
        "validation": {name: evaluation(labels[validation], val_scores, value) for name, value in thresholds.items()},
        "test": {name: evaluation(labels[test], scores, value) for name, value in thresholds.items()},
    }

    for partition, rows, probability in (("validation", validation, val_scores), ("test", test, scores)):
        pd.DataFrame({
            "source_row_index": rows, "ID": raw.ID.to_numpy()[rows],
            "actual_default": labels[rows], "score": probability,
        }).to_csv(RESULTS / f"ebm_{partition}_predictions.csv", index=False, float_format="%.17g")
    export_terms(model)
    write_json(RESULTS / "ebm_metrics.json", results)

    print({k: round(results["test"]["capacity_f1"][k], 4) for k in ("roc_auc", "average_precision", "recall")})


if __name__ == "__main__":
    main()
