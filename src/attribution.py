"""KernelSHAP and Integrated Gradients on the 23 original fields, scored with BEExAI.

Each customer is one row of 23 fields. A one-hot group enters or leaves a coalition as a whole, so every
synthetic row keeps exactly one level per categorical field. Inputs are shifted so that zero is the training
median (numerical) or most common level (categorical). BEExAI removes a field by setting it to zero, which
therefore means "replace with the typical training value". Run with python -m src.attribution.
"""

import hashlib
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shap
import torch
from beexai.evaluate.metrics.get_results import get_all_metrics

from src.common import MODELS, RESULTS, load_data, load_split, load_test_scores, write_json
from src.credit_model import CATEGORICAL, CATEGORY_LEVELS, NUMERICAL, RAW_FEATURES, CreditPredictor

ORDER = [*NUMERICAL, *CATEGORICAL]
N_NUM = len(NUMERICAL)
SIZES = [len(CATEGORY_LEVELS[f]) for f in CATEGORICAL]
OFFSETS = N_NUM + np.r_[0, np.cumsum(SIZES)[:-1]]
BACKGROUND_SEED, BACKGROUND_N = 6203, 100
COALITION_SEED, SHAP_SAMPLES = 6223, 2048
METRIC_SEED, RADIUS, SUBRATIO, IG_STEPS = 6213, 0.05, 0.2, 32
WORKERS = 3


class Space:
    """Maps shifted 23-field rows to the saved MLP."""

    def __init__(self):
        torch.set_num_threads(3)
        self.predictor = CreditPredictor(MODELS, device="cpu")
        raw, _ = load_data()
        self.raw = raw.set_index("ID").loc[:, list(RAW_FEATURES)]
        self.train_ids = pd.Series(load_split()["train"])
        train = self.fields(self.raw.loc[self.train_ids])
        self.reference = np.r_[np.median(train[:, :N_NUM], axis=0),
                               [np.bincount(train[:, j].astype(int)).argmax() for j in range(N_NUM, 23)]]
        net = self.predictor.model.network
        weight = net[0].weight.detach()
        self.num_weight = weight[:, :N_NUM].T
        self.cat_weight = weight[:, N_NUM:].T
        self.bias, self.rest = net[0].bias.detach(), net[1:]
        self.shift = torch.as_tensor(self.reference, dtype=torch.float64)
        self.cat_offsets = torch.as_tensor(OFFSETS - N_NUM)

    def fields(self, frame):
        """Standardised numericals and category positions, unshifted."""
        encoded = self.predictor.transform(frame)
        positions = [encoded[:, o:o + s].argmax(axis=1) for o, s in zip(OFFSETS, SIZES)]
        return np.column_stack([encoded[:, :N_NUM].astype(np.float64), *positions])

    def shifted(self, ids):
        return self.fields(self.raw.loc[ids]) - self.reference

    def background(self, seed):
        return self.shifted(self.train_ids.sample(BACKGROUND_N, random_state=seed))

    def logits(self, inputs):
        values = torch.as_tensor(np.asarray(inputs), dtype=torch.float64) + self.shift
        index = values[:, N_NUM:].round().long() + self.cat_offsets
        hidden = values[:, :N_NUM].float() @ self.num_weight + self.bias
        hidden = hidden + self.cat_weight[index].sum(dim=1)
        return self.rest(hidden).squeeze(-1)

    @torch.inference_mode()
    def positive(self, inputs):
        inputs = np.asarray(inputs)
        return torch.cat([torch.sigmoid(self.logits(inputs[i:i + 8192]))
                          for i in range(0, len(inputs), 8192)]).numpy().astype(np.float64)

    def encode(self, inputs):
        values = np.asarray(inputs, dtype=np.float64) + self.reference
        encoded = np.zeros((len(values), 95), dtype=np.float32)
        encoded[:, :N_NUM] = values[:, :N_NUM]
        for j, offset in enumerate(OFFSETS):
            encoded[np.arange(len(values)), offset + values[:, N_NUM + j].round().astype(int)] = 1
        return torch.from_numpy(encoded)


SPACE = None


def start_worker():
    global SPACE
    SPACE = Space()


def kernel_chunk(job):
    rows, background_seed, seed, samples = job
    explainer = shap.KernelExplainer(SPACE.positive, SPACE.background(background_seed))
    values = []
    for row in rows:
        # A fixed coalition draw per row keeps results independent of the chunking.
        np.random.seed(seed)
        values.append(explainer.shap_values(row, nsamples=samples, l1_reg=0.0, silent=True))
    return np.array(values), float(explainer.expected_value)


def ig_chunk(job):
    rows, background_seed = job
    baselines = SPACE.encode(SPACE.background(background_seed))
    nodes, weights = np.polynomial.legendre.leggauss(IG_STEPS)
    alphas = torch.as_tensor((nodes + 1) / 2, dtype=torch.float32)[:, None, None]
    weights = torch.as_tensor(weights / 2, dtype=torch.float32)[:, None, None]
    values = []
    for row in SPACE.encode(rows):
        # Path integral from every background customer to the account, averaged over customers.
        delta = row - baselines
        path = (baselines + alphas * delta).reshape(-1, 95).requires_grad_(True)
        gradient, = torch.autograd.grad(SPACE.predictor.predict_proba_tensor(path).sum(), path)
        attribution = ((gradient.reshape(IG_STEPS, -1, 95) * weights).sum(dim=0) * delta).mean(dim=0).numpy()
        values.append(np.r_[attribution[:N_NUM], [attribution[o:o + s].sum() for o, s in zip(OFFSETS, SIZES)]])
    return np.array(values), None


class Explainer:
    task = "classification"

    def __init__(self, method, pool, background_seed=BACKGROUND_SEED, seed=COALITION_SEED, samples=SHAP_SAMPLES):
        self.method, self.pool = method, pool
        self.background_seed, self.seed, self.samples = background_seed, seed, samples
        self.calls = []

    def explain(self, inputs, label=None, absolute=False):
        rows = np.asarray(inputs, dtype=np.float64)
        chunks = np.array_split(rows, min(len(rows), 4 * WORKERS))
        if self.method == "KernelSHAP":
            jobs = [(c, self.background_seed, self.seed, self.samples) for c in chunks]
            results = list(self.pool.map(kernel_chunk, jobs))
            self.base = results[0][1]
        else:
            results = list(self.pool.map(ig_chunk, [(c, self.background_seed) for c in chunks]))
        values = torch.as_tensor(np.concatenate([r[0] for r in results]), dtype=torch.float32)
        if values.shape != inputs.shape or not torch.isfinite(values).all():
            raise ValueError("Expected one finite attribution per field.")
        self.calls.append(values.numpy())
        return values

    @staticmethod
    def feature_order(attributions):
        return torch.argsort(attributions, dim=1, descending=True)


class BenchmarkModel:
    def __init__(self, space):
        self.space = space

    def predict_proba(self, inputs):
        positive = torch.as_tensor(self.space.positive(inputs), dtype=torch.float32)
        return torch.stack((1 - positive, positive), dim=1)


def frame(values, ids):
    return pd.DataFrame(values, index=pd.Index(ids, name="ID"), columns=ORDER).loc[:, list(RAW_FEATURES)]


def explain_accounts(ids):
    """KernelSHAP values for a few customers in this process, with the settings of the report."""
    if SPACE is None:
        start_worker()
    values, base = kernel_chunk((SPACE.shifted(ids), BACKGROUND_SEED, COALITION_SEED, SHAP_SAMPLES))
    return frame(values, ids), base


def main():
    space = Space()
    sample = pd.read_csv(RESULTS / "explained_sample.csv")
    cases = pd.read_csv(RESULTS / "local_cases.csv").ID.tolist()
    tested = load_test_scores()
    missed = tested.loc[tested.actual_default.eq(1) & tested.predicted_default.eq(0)]
    # Third case: the missed default whose score is closest to the median missed default.
    cases.append(int(missed.loc[(missed.score - missed.score.median()).abs().idxmin(), "ID"]))
    ids = list(dict.fromkeys([*sample.ID, *cases]))
    positions = [ids.index(i) for i in sample.ID]
    rows = torch.as_tensor(space.shifted(ids), dtype=torch.float32)
    scores = space.predictor.predict_proba(space.raw.loc[ids])[:, 1]
    np.testing.assert_allclose(space.positive(rows), scores, atol=1e-6)
    reference_score = float(space.positive(np.zeros((1, 23)))[0])
    radius = torch.tensor([RADIUS] * N_NUM + [0.0] * len(CATEGORICAL))
    results, frames, importance = [], {}, []
    with ProcessPoolExecutor(WORKERS, initializer=start_worker) as pool:
        background_mean = float(space.positive(space.background(BACKGROUND_SEED)).mean())
        for method in ("KernelSHAP", "IntegratedGradients"):
            explainer = Explainer(method, pool)
            values = explainer.explain(rows)
            frames[method] = frame(values.numpy(), ids)
            residual = np.abs(background_mean + values.numpy().sum(axis=1) - scores)
            draws = []
            for metric_seed in range(METRIC_SEED, METRIC_SEED + 20):
                random.seed(metric_seed), np.random.seed(metric_seed), torch.manual_seed(metric_seed)
                draws.append(float(get_all_metrics(
                    rows[positions], label=1, model=BenchmarkModel(space), exp=explainer,
                    attributions=values[positions], metrics_to_get=["FaithCorr"],
                    baseline="zero", subratio_faith=SUBRATIO, radius=radius, device="cpu", use_random=False,
                ).iloc[0].FaithCorr))
            torch.manual_seed(METRIC_SEED)
            sensitivity = float(get_all_metrics(
                rows[positions], label=1, model=BenchmarkModel(space), exp=explainer,
                attributions=values[positions], metrics_to_get=["Sensitivity"],
                baseline="zero", subratio_faith=SUBRATIO, radius=radius, device="cpu", use_random=False,
            ).iloc[0].Sensitivity)
            others = get_all_metrics(
                rows[positions], label=1, model=BenchmarkModel(space), exp=explainer,
                attributions=values[positions],
                metrics_to_get=["Comprehensiveness", "Sufficiency", "Complexity", "Sparseness"],
                baseline="zero", radius=radius, device="cpu", use_random=True,
            )
            # BEExAI returns (metric, comparator) columns. The random comparator ranks fields at random.
            others = {metric if source == "Original" else f"random_{metric}": float(value)
                      for (metric, source), value in others.iloc[0].items()}
            original = values[positions].numpy()
            change = np.max([np.linalg.norm(call - original, axis=1) for call in explainer.calls[-5:]], axis=0)
            results.append({
                "method": method, "n_eval": len(sample), "FaithCorr": draws[0],
                "FaithCorr_mean_20_draws": float(np.mean(draws)), "FaithCorr_sd_20_draws": float(np.std(draws, ddof=1)),
                "Sensitivity": sensitivity, **others,
                "median_max_relative_change": float(np.median(change / np.linalg.norm(original, axis=1))),
                "max_completeness_error": float(residual.max()),
            })
            print(results[-1], flush=True)
            means = frames[method].loc[sample.ID].abs().mean().sort_values(ascending=False, kind="stable")
            importance += [{"method": method, "rank": k, "feature": f, "mean_abs_attribution": v}
                           for k, (f, v) in enumerate(means.items(), 1)]
        repeat = frame(Explainer("KernelSHAP", pool, seed=COALITION_SEED + 1).explain(rows).numpy(), ids)
        first = frames["KernelSHAP"]
        seed_change = np.linalg.norm(repeat - first, axis=1) / np.linalg.norm(first, axis=1)
        checks = []
        for seed in range(BACKGROUND_SEED, BACKGROUND_SEED + 5):
            explainer = Explainer("KernelSHAP", pool, background_seed=seed)
            local = frame(explainer.explain(rows[[ids.index(i) for i in cases]]).numpy(), cases)
            checks += [{"background_seed": seed, "base": explainer.base, "ID": i, "PAY_0": local.loc[i, "PAY_0"],
                        "PAY_0_rank": int(local.loc[i].abs().rank(ascending=False).PAY_0)} for i in cases]
    print(pd.DataFrame(checks).to_string(), "\nseed change", np.median(seed_change), flush=True)
    pd.DataFrame(results).to_csv(RESULTS / "beexai_metrics.csv", index=False)
    pd.DataFrame(importance).to_csv(RESULTS / "xai_global_importance.csv", index=False)
    pd.DataFrame(checks).to_csv(RESULTS / "shap_background_check.csv", index=False)
    frames["KernelSHAP"].to_csv(RESULTS / "shap_attributions_23.csv")
    frames["IntegratedGradients"].to_csv(RESULTS / "ig_attributions_23.csv")
    write_json(RESULTS / "xai_metadata.json", {
        "mlp_sha256": hashlib.sha256((MODELS / "mlp_credit.pt").read_bytes()).hexdigest(),
        "background": f"{BACKGROUND_N} training accounts, seed {BACKGROUND_SEED}", "base_value": background_mean,
        "typical_profile_score": reference_score,
        "typical_profile": dict(zip(ORDER, space.reference.tolist())),
        "shap_samples": SHAP_SAMPLES, "coalition_seed": COALITION_SEED, "ig_steps": IG_STEPS,
        "noise": f"uniform +/-{RADIUS} on 14 standardised numericals, none on categories",
        "faithfulness_subset_fields": int(SUBRATIO * 23), "metric_seed": METRIC_SEED,
        "median_relative_change_between_coalition_seeds": float(np.median(seed_change)),
        "results": results,
    })


if __name__ == "__main__":
    main()
