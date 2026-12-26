# Verify, Then Explain: Accountable Review of Credit Card Default Alerts

Code, trained model and results for the WQF7009 Explainable AI alternative assessment.

A neural network flags cardholders who may miss their next payment, so that a person can review them. This project explains each flag, tests whether the explanations can be trusted, and shows where the model treats groups differently.

**Start here:** [`demo.ipynb`](demo.ipynb) walks through the main results and opens directly on GitHub with its output.

![Analyst dashboard for Account 9191](results/figures/fig1_2_dashboard.png)

## Main results

Data: 30,000 credit card customers in Taiwan (2005), 23 features. Test set: 4,500 customers.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC* |
|---|---|---|---|---|---|---|
| **MLP (explained model)** | 0.783 | 0.508 | 0.579 | 0.542 | 0.775 | 0.553 |
| Logistic regression | 0.774 | 0.491 | 0.580 | 0.532 | 0.760 | 0.539 |
| Gradient-boosted trees | 0.782 | 0.507 | 0.577 | 0.540 | 0.783 | 0.551 |
| EBM (interpretable) | 0.763 | 0.474 | 0.645 | 0.546 | 0.781 | 0.554 |

\* Average precision, the scikit-learn summary of the precision-recall curve.

- **Feature importance (KernelSHAP, Integrated Gradients).** The September repayment status matters most. SHAP rankings beat random rankings: removing the top fields moves the score by 0.153, against 0.020 for random fields.
- **Counterfactuals (DiCE).** When only documented status codes and realistic payments are allowed, 37 of 100 flagged customers have a counterfactual in Scenario A (September only) and 71 in Scenario B (August and September). dice-ml 0.12 restarts its random generator for every field, which often gives both months the same payment; `IndependentDice` in `src/counterfactual.py` draws each field independently.
- **Fairness.** Men who did not default are flagged 4.9 percentage points more often than women. Over five retraining runs, leaving out sex, age and marital status narrows this gap from 5.0 to 3.1 points but does not close it.
- **Concept test (TCAV).** The model relies on the concept "persistent arrears": the TCAV score is 1.00, against 0.45 for random concepts.
- **Interpretable alternative.** The EBM performs about as well as the MLP.

![Local explanations for three customers](results/figures/fig3_2_local.png)

## Run it

Tested with Python 3.13 on Windows 11. The notebook takes under a minute and does not need a GPU.

```
pip install -r requirements.txt
jupyter notebook demo.ipynb
```

To rebuild every result and figure from the supplied model (about 10 minutes on a laptop):

```
python run_all.py
```

Add `--train` to train the MLP and the EBM again first. This replaces the files in `models/`, and other hardware may give a slightly different model, so skip it to keep the model of the report.

Two checks always retrain temporary models: `fairness` (Table B.4) and the tuning part of `extra_checks` (Table B.7). Their numbers depend on the hardware. The report used an NVIDIA RTX 5060 Laptop GPU, where the false-alarm gap between men and women fell from 5.0 to 3.1 points. On a CPU it fell from 4.0 to 3.1 points. The gap fell in all five runs on both.

To check the saved results against the data and the model (a few seconds):

```
python -m pytest tests
```

## Where each part of the report comes from

| Step (`python -m src.NAME`) | What it does | Report |
|---|---|---|
| `train_mlp` | Splits the data, trains the MLP, audits subgroups | 2.2, 2.3, Table B.2 |
| `train_ebm` | Trains the Explainable Boosting Machine | 4.2, Figure 4.1 |
| `evaluate_models` | Baselines, confidence intervals, calibration | 2.4, Tables 1.3, 2.5, B.3 |
| `fairness` | Changes or removes sex, age and marital status | 1.5.3, Table B.4 |
| `select_accounts` | Chooses the customers to explain | 3.4 |
| `attribution` | KernelSHAP, Integrated Gradients, BEExAI scores | 3.4.1, 3.5, Tables 3.4, B.6 |
| `counterfactual` | DiCE search with payment rules | 3.4.2, Table B.5 |
| `counterfactual_quality` | Validity, proximity, sparsity, diversity | Tables 3.3, 3.4 |
| `concept` | TCAV for "persistent arrears" | 4.1 |
| `extra_checks` | Record checks, coverage by subgroup, chance level of the SHAP and DiCE agreement, drift, tuning, remaining proxies, equal review quota, grid search | 1.4, 1.5, 2.2, 2.4, 3.1, 3.4.2, 3.5, Table B.7 |
| `figures` | Draws all report figures | All figures |

## Folders

```
demo.ipynb        guided tour with saved output
run_all.py        rebuilds all results
src/              one file per step, plus shared code (common.py, credit_model.py)
tests/            checks that the saved results fit the data, the model and the rules
data/             the UCI dataset
models/           trained MLP, preprocessing and feature list
results/          tables (CSV, JSON) and figures (PNG)
```

## Data and licence

*Default of Credit Card Clients*, I-Cheng Yeh, [UCI Machine Learning Repository](https://doi.org/10.24432/C55S3H), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/UCI_Credit_Card.csv` is the CSV copy from [Zenodo](https://zenodo.org/records/12524822). The column `PAY_0` is the September 2005 repayment status.

The analysis is for coursework. The model should not be used for real credit decisions.
