"""Do the saved results fit the data, the model and the rules? Run with python -m pytest tests."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RESULTS, load_experiment  # noqa: E402
from src.counterfactual import CODE_SETS, SCENARIOS, payment_cap, periods  # noqa: E402
from src.credit_model import RAW_FEATURES, TARGET  # noqa: E402

FIELDS = list(RAW_FEATURES)
RAW, IDS, MODEL = load_experiment()


def score(frame):
    return MODEL.predict_proba(frame[FIELDS])[:, 1]


def final_flips():
    flips = pd.read_csv(RESULTS / "counterfactual_flips.csv")
    return flips[flips.codes.eq("documented") & flips.accounting_pass & flips.statement_pass].reset_index(drop=True)


def test_split_is_complete_and_stratified():
    assert [len(IDS[n]) for n in ("train", "validation", "test")] == [21000, 4500, 4500]
    assert len({i for rows in IDS.values() for i in rows}) == len(RAW) == 30000
    rates = [RAW.loc[rows, TARGET].mean() for rows in IDS.values()]
    assert max(rates) - min(rates) < 0.001


def test_saved_model_gives_the_saved_scores():
    saved = pd.read_csv(RESULTS / "mlp_test_predictions.csv").set_index("ID")
    assert np.allclose(score(RAW.loc[saved.index]), saved.score, atol=1e-6)
    matrix = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))["mlp"]["test"]["confusion_matrix"]
    assert pd.crosstab(RAW.loc[saved.index, TARGET], saved.score.ge(MODEL.threshold)).to_numpy().tolist() == matrix


def test_shap_values_add_up_to_the_score():
    values = pd.read_csv(RESULTS / "shap_attributions_23.csv", index_col="ID")
    base = json.loads((RESULTS / "xai_metadata.json").read_text(encoding="utf-8"))["base_value"]
    assert np.allclose(base + values[FIELDS].sum(axis=1), score(RAW.loc[values.index]), atol=1e-5)


def test_counterfactuals_clear_the_flag_and_keep_locked_fields():
    flips = final_flips()
    assert (score(flips) < MODEL.threshold).all()
    for scenario, editable in SCENARIOS.items():
        rows = flips[flips.scenario.eq(scenario)]
        locked = [f for f in FIELDS if f not in editable]
        assert (rows[locked].to_numpy() == RAW.loc[rows.ID, locked].to_numpy()).all()


def test_counterfactuals_follow_the_payment_and_status_rules():
    flips = final_flips()
    for scenario in SCENARIOS:
        for row in flips[flips.scenario.eq(scenario)].to_dict("records"):
            before = RAW.loc[row["ID"]]
            for status, payment, bill in periods(scenario):
                assert row[status] == before[status] or (row[status] < before[status] and row[status] in CODE_SETS["documented"])
                assert 0 <= row[payment] <= payment_cap(before, payment, bill)
                assert not (row[status] == -1 and row[payment] == 0 and before[bill] > 0)
