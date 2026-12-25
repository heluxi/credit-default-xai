"""Choose the test customers that are explained. Run with python -m src.select_accounts.

200 customers for the global view, two local cases, and 100 flagged customers for the counterfactual search.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import RESULTS, load_experiment, load_test_scores

SAMPLE_SEED, QUERY_SEED = 4203, 4204
SAMPLE_N, QUERY_N = 200, 100


def local_cases(x, scores, threshold):
    """A typical correct flag with repeated delays, and a false alarm just above the cutoff."""
    frame = scores.set_index("ID").join(x)
    flagged = frame.predicted_default.eq(1)
    repeated = frame.loc[flagged & frame.actual_default.eq(1)
                         & frame.PAY_0.ge(2) & frame.PAY_2.ge(2) & frame.PAY_3.ge(1)]
    correct = (repeated.score - repeated.score.median()).abs().sort_values().index[0]
    borderline = frame.loc[flagged & frame.actual_default.eq(0)
                           & frame.PAY_0.ge(1) & frame.score.ge(threshold + 0.015)]
    false_alarm = borderline.sort_values("score").index[0]
    return pd.DataFrame({"role": ["correct flag, repeated delays", "false alarm near the cutoff"],
                         "ID": [int(correct), int(false_alarm)]}).merge(
        scores[["ID", "actual_default", "score"]], on="ID", validate="one_to_one")


def main():
    raw, _, predictor = load_experiment()
    scores = load_test_scores()
    sample, _ = train_test_split(scores, train_size=SAMPLE_N, stratify=scores.actual_default, random_state=SAMPLE_SEED)
    cases = local_cases(raw, scores.drop(columns="source_row_index"), predictor.threshold)
    flagged = scores.loc[scores.score.ge(predictor.threshold)]
    others = flagged.loc[~flagged.ID.isin(cases.ID)].sample(n=QUERY_N - len(cases), random_state=QUERY_SEED)
    queries = flagged.set_index("ID").loc[[*cases.ID, *others.ID]].reset_index()
    for name, frame in (("explained_sample", sample), ("local_cases", cases), ("counterfactual_queries", queries)):
        frame.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.17g")
    print(cases.to_string(index=False))


if __name__ == "__main__":
    main()
