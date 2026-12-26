"""Draw every figure of the report from the saved results. Run with python -m src.figures."""

import json
import textwrap

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from sklearn.metrics import precision_recall_curve, roc_curve

from src.common import FIGURES, MODELS, RESULTS, load_data
from src.credit_model import RAW_FEATURES, TARGET, canonicalize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, BLUE, RED, ORANGE, GREY, LIGHT, PALE = "#1f3864", "#2e74b5", "#b5483a", "#d08a2e", "#6b7280", "#d9e2f3", "#eaf1fb"
MONTH = {"0": "Sep", "1": "Sep", "2": "Aug", "3": "Jul", "4": "Jun", "5": "May", "6": "Apr"}
CUTOFF = json.loads((MODELS / "feature_schema.json").read_text(encoding="utf-8"))["threshold"]
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.6, "axes.titleweight": "bold", "axes.titlecolor": NAVY})


def name(field):
    if field.startswith("PAY_AMT"):
        return f"Payment {MONTH[field[-1]]}"
    if field.startswith("PAY_"):
        return f"Repayment status {MONTH[field[-1]]}"
    if field.startswith("BILL_AMT"):
        return f"Statement {MONTH[field[-1]]}"
    return {"LIMIT_BAL": "Credit limit", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status",
            "AGE": "Age"}[field]


def save(fig, file):
    fig.savefig(FIGURES / file, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, title, body="", face=PALE, edge=BLUE, size=7.4, wrap=30, title_color=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=face, ec=edge, lw=1))
    ax.text(x + w / 2, y + h - 2, title, ha="center", va="top", fontsize=size + 0.6, weight="bold",
            color=title_color)
    if body:
        ax.text(x + w / 2, y + h - 8, textwrap.fill(body, wrap), ha="center", va="top", fontsize=size, color="#222222", linespacing=1.2)


def arrow(ax, a, b, color=GREY, style="-", bend=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=1.3, color=color, linestyle=style,
                                 connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0))


def workflow(held):
    # Drawn at print size (15.2 cm wide), so the font sizes below are the sizes on the page.
    fig, ax = plt.subplots(figsize=(6.1, 3.25))
    fig.subplots_adjust(0.05, 0, 1, 1)
    ax.set(xlim=(-0.6, 100.6), ylim=(0, 110))
    ax.axis("off")
    top, y = 71, 32
    box(ax, 0, top, 21.5, 28, "1  Monthly data", "Limit, demographics, six months of status, statements and payments", wrap=21)
    box(ax, 26, top, 21.5, 28, "2  Tabular MLP", f"Default probability, cutoff {CUTOFF:.3f}; the EBM runs beside it as challenger", wrap=21)
    box(ax, 52, top, 21.5, 28, "3  Record check", "Payment vs settled statement; late code with nothing owed", wrap=21)
    box(ax, 78, top, 22, 28, "4  Explain + check", "KernelSHAP reasons, DiCE edits; defined codes only; do both agree?", wrap=21)
    for x in (21.5, 47.5, 73.5):
        arrow(ax, (x + 0.4, top + 14), (x + 4.2, top + 14), NAVY)
    ax.text(75.75, top + 16.5, "pass", ha="center", fontsize=6.8, color=NAVY)
    ax.plot([62.75, 62.75, 10.75], [top + 28.3, 104, 104], color=RED, lw=1.3)
    arrow(ax, (10.75, 104), (10.75, top + 28.4), RED)
    ax.text(36.75, 105.2, f"fail ({held:.0%} of flags): back to the ledger, no explanation or notice yet", ha="center", va="bottom", fontsize=7.2, color=RED)
    box(ax, 0, y, 21.5, 28, "Credit risk analyst", "Case dashboard: confirm records, then clear, contact or escalate", "#ffffff", wrap=21)
    box(ax, 26, y, 21.5, 28, "Cardholder", "Notice, what-if on confirmed records, dispute form", "#ffffff", wrap=21)
    arrow(ax, (21.9, y + 14), (25.7, y + 14), NAVY)
    box(ax, 52, y, 21.5, 28, "Model governance", "Global ranking, subgroup error rates, drift report", "#ffffff", wrap=21)
    box(ax, 78, y, 22, 28, "Regulator / auditor", "Versioned evidence pack and case log", "#ffffff", wrap=21)
    ax.plot([89, 89], [top, 65.5], color=NAVY, lw=1.3)
    ax.plot([10.75, 89], [65.5, 65.5], color=NAVY, lw=1.3)
    for x in (10.75, 62.75, 89):
        arrow(ax, (x, 65.5), (x, y + 28.3), NAVY)
    box(ax, 0, 1, 100, 22, "5  Human decision, appeal and monitoring loop",
        "An analyst decides every case. Upheld disputes correct the record and trigger a rescore. Overrides, dispute "
        "outcomes, subgroup gaps and score drift go to governance, which can recalibrate, retrain or withdraw the model.",
        LIGHT, wrap=116)
    for x in (10.75, 36.75, 62.75, 89):
        arrow(ax, (x, y - 0.3), (x, 23.4))
    ax.plot([0, -3, -3], [12, 12, top + 14], color=RED, lw=1.3, ls="--", clip_on=False)
    arrow(ax, (-3, top + 14), (-0.3, top + 14), RED)
    ax.patches[-1].set_clip_on(False)
    ax.text(-4.6, 48, "corrected records, retraining", rotation=90, ha="center", va="center", fontsize=7.2, color=RED)
    save(fig, "fig1_1_workflow.png")


def dashboard(shap_values, raw, cases):
    account = 9191
    row, values = raw.loc[account], shap_values.loc[account]
    fig = plt.figure(figsize=(5.9, 5.1))
    fig.add_artist(Rectangle((0, 0), 1, 1, fc="#f7f9fc", ec=NAVY, lw=1.2, transform=fig.transFigure, zorder=-10))
    fig.add_artist(Rectangle((0, 0.935), 1, 0.065, fc=NAVY, transform=fig.transFigure, zorder=-9))
    fig.text(0.02, 0.967, "Monthly risk review", color="white", weight="bold", va="center", fontsize=10.5)
    fig.text(0.98, 0.967, "Account 9191   |   September 2005 cycle   |   model v1", color="white", va="center",
             ha="right", fontsize=8)

    def panel(x, y, w, h, title):
        fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008", fc="white",
                                      ec="#c5cfdf", lw=0.8, transform=fig.transFigure, zorder=-8))
        fig.text(x + 0.012, y + h - 0.027, title, weight="bold", color=NAVY, fontsize=8.8, va="center")

    panel(0.02, 0.665, 0.37, 0.25, "A  Score and queue position")
    ax = fig.add_axes([0.045, 0.759, 0.32, 0.026])
    ax.barh(0, 1, color="#e5e7eb"), ax.barh(0, cases["score"][account], color=RED)
    ax.axvline(CUTOFF, color=NAVY, lw=2)
    ax.set(xlim=(0, 1), yticks=[], xticks=[0, CUTOFF, 1])
    ax.set_xticklabels(["0", f"cutoff {CUTOFF:.3f}", "1"], fontsize=7)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.text(0.045, 0.822, f"{cases['score'][account]:.1%}", fontsize=17, weight="bold", color=RED, va="center")
    fig.text(0.195, 0.822, f"default probability\nQueue: {cases['position']} of {cases['flags']:,}", fontsize=7.8, va="center")
    fig.text(0.045, 0.692, f"Margin above cutoff: {cases['score'][account] - CUTOFF:.3f}. About\nhalf of all flags are correct ({cases['precision']:.1%}).", fontsize=7.4, va="center", color=GREY)

    panel(0.405, 0.665, 0.575, 0.25, "B  Six-month record (record check: passed)")
    ax = fig.add_axes([0.412, 0.675, 0.563, 0.19])
    ax.axis("off")
    months = [6, 5, 4, 3, 2, 1]
    status = ["PAY_0" if m == 1 else f"PAY_{m}" for m in months]
    cells = [[str(int(row[s])) for s in status], [f"{int(row[f'BILL_AMT{m}']):,}" for m in months],
             [f"{int(row[f'PAY_AMT{m}']):,}" for m in months]]
    labels = ["Status code", "Statement NT$", "Paid NT$"]
    table = ax.table([[label] + line for label, line in zip(labels, cells)], colLabels=[""] + [MONTH[str(m)] for m in months],
                     loc="center", cellLoc="right", colWidths=[0.255] + [0.745 / 6] * 6, bbox=[0.0, 0.02, 0.99, 0.95])
    table.auto_set_font_size(False), table.set_fontsize(7.2)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dde3ee")
        if r == 0:
            cell.set_facecolor(LIGHT)
        if c == 0:
            cell.set_text_props(ha="left")
        if r == 1 and c >= 1 and int(cells[0][c - 1]) > 0:
            cell.set_facecolor("#f6d5d0")

    panel(0.02, 0.27, 0.47, 0.375, "C  Why it was flagged (KernelSHAP)")
    ax = fig.add_axes([0.232, 0.315, 0.245, 0.275])
    top = values.loc[values.abs().nlargest(6).index][::-1]
    ax.barh([name(f) for f in top.index], top, color=[RED if v > 0 else BLUE for v in top])
    ax.axvline(0, color=GREY, lw=0.8), ax.tick_params(labelsize=7.4, length=0)
    ax.set_xlim(min(0, top.min()) * 1.3 - 0.02, top.max() * 1.36)
    for i, v in enumerate(top):
        ax.text(v + (0.004 if v > 0 else -0.004), i, f"{v:+.3f}", va="center", ha="left" if v > 0 else "right", fontsize=7.6)
    ax.set_xticks([]), ax.spines[["left", "bottom"]].set_visible(False)
    fig.text(0.035, 0.283, f"Red raises the score from an average of {cases['average']:.1%}.", fontsize=7.4, color=GREY)

    panel(0.51, 0.27, 0.47, 0.375, "D  What would change the flag (DiCE)")
    best = cases["cf"].iloc[0]
    words = {-1: "paid duly", 1: "one month late"}
    words |= {k: f"{k} months late" for k in range(2, 9)}
    lines = [("September record only", "No September correction was found that clears the flag."),
             ("Both recent months", f"Aug: {words[int(best.PAY_2)]}, NT\\${int(best.PAY_AMT2):,} paid.\nSep: {words[int(best.PAY_0)]}, NT\\${int(best.PAY_AMT1):,} paid.\nScore {cases['score'][account]:.3f} \u2192 {best.score_after:.3f} (no flag)")]
    y = 0.578
    for head, body in lines:
        fig.text(0.525, y, head, fontsize=8, weight="bold", color=BLUE, va="top")
        text = "\n".join(textwrap.fill(line, 44) for line in body.split("\n"))
        fig.text(0.525, y - 0.027, text, fontsize=8, va="top", linespacing=1.35)
        y -= 0.115
    fig.text(0.525, 0.302, textwrap.fill("Use for record checks. This is a model rescore, not a promise that paying "
             "prevents default.", 48), fontsize=7.4, color=GREY, va="center")

    panel(0.02, 0.02, 0.96, 0.23, "E  Analyst action (required, logged)")
    for x, label, color in ((0.045, "Records verified:\nstart outreach", BLUE), (0.28, "Record wrong:\ncorrect and rescore", BLUE),
                            (0.515, "Unclear:\nescalate to senior", BLUE), (0.75, "Clear flag:\nstate the reason", GREY)):
        fig.add_artist(FancyBboxPatch((x, 0.105), 0.205, 0.08, boxstyle="round,pad=0,rounding_size=0.01", fc="white",
                                      ec=color, lw=1.2, transform=fig.transFigure))
        fig.text(x + 0.1025, 0.145, label, ha="center", va="center", fontsize=7.6, color=color, weight="bold")
    fig.text(0.045, 0.062, textwrap.fill("Notice preview: \u201cAn automated score selected your account for a manual check because our records show late payments from "
             "June to September. If an entry is wrong, tell us and we will review it. No decision has been made.\u201d", 112),
             fontsize=7.4, va="center", style="italic", linespacing=1.35)
    fig.savefig(FIGURES / "fig1_2_dashboard.png", dpi=260, facecolor="white")
    plt.close(fig)


def exploratory(raw):
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.6), gridspec_kw={"width_ratios": [0.7, 1.25, 1.35]})
    counts = raw[TARGET].value_counts().sort_index()
    axes[0].bar(["No default", "Default"], counts, color=[BLUE, RED], width=0.65)
    for i, c in enumerate(counts):
        axes[0].text(i, c + 300, f"{c:,}\n{c / len(raw):.1%}", ha="center", fontsize=7.5)
    axes[0].set(title="(a) Target", ylim=(0, 28500), yticks=[])
    axes[0].spines["left"].set_visible(False), axes[0].tick_params(labelsize=7.5)
    rate = raw.groupby("PAY_0")[TARGET].agg(["mean", "size"])
    axes[1].bar(rate.index.astype(str), rate["mean"], color=[BLUE if i <= 0 else RED for i in rate.index])
    axes[1].axhline(raw[TARGET].mean(), color=GREY, ls="--", lw=0.9)
    axes[1].set(title="(b) Default rate by September status", xlabel="PAY_0 code (codes 5 to 8: n < 30 each)", ylim=(0, 0.9))
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].tick_params(labelsize=7.5)
    axes[1].xaxis.label.set_size(7.5)
    fields = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "BILL_AMT1", "BILL_AMT2", "PAY_AMT1", "PAY_AMT2", TARGET]
    corr = raw[fields].corr(method="spearman")
    image = axes[2].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = ["Limit", "Age", "Status Sep", "Status Aug", "Bill Sep", "Bill Aug", "Paid Sep", "Paid Aug", "Default"]
    axes[2].set_xticks(range(9), labels, rotation=60, ha="right", fontsize=7), axes[2].set_yticks(range(9), labels, fontsize=7)
    for i in range(9):
        for j in range(9):
            axes[2].text(j, i, f"{corr.iat[i, j]:.1f}", ha="center", va="center", fontsize=6,
                         color="white" if abs(corr.iat[i, j]) > 0.6 else "#222222")
    axes[2].set_title("(c) Spearman correlation"), axes[2].spines[:].set_visible(False), axes[2].tick_params(length=0)
    fig.colorbar(image, ax=axes[2], shrink=0.75).ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    save(fig, "fig2_1_eda.png")


def training():
    history = pd.read_csv(RESULTS / "mlp_training_history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.15))
    axes[0].plot(history.epoch, history.train_loss, color=BLUE, marker="o", ms=3, label="Training (dropout on)")
    axes[0].plot(history.epoch, history.validation_loss, color=RED, marker="o", ms=3, label="Validation")
    axes[0].set(title="(a) Binary cross-entropy", xlabel="Epoch"), axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].plot(history.epoch, history.validation_average_precision, color=RED, marker="o", ms=3)
    axes[1].set(title="(b) Validation average precision", xlabel="Epoch")
    for ax in axes:
        ax.axvline(6, color=GREY, ls="--", lw=0.9), ax.set_xticks(range(2, 19, 4))
    axes[1].text(6.3, axes[1].get_ylim()[0] + 0.0008, "epoch 6 kept", fontsize=7.5, color=GREY)
    fig.tight_layout()
    save(fig, "fig2_2_training.png")


def test_evaluation(evaluation):
    mlp = pd.read_csv(RESULTS / "mlp_test_predictions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(5.9, 1.75))
    matrix = np.array(evaluation["mlp"]["test"]["confusion_matrix"])
    axes[0].imshow(matrix, cmap="Blues", vmax=4200, aspect="auto")
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, f"{matrix[i, j]:,}\n({matrix[i, j] / matrix[i].sum():.1%})", ha="center", va="center",
                         fontsize=8, color="white" if matrix[i, j] > 2200 else "#111111")
    axes[0].set_xticks([0, 1], ["Not flagged", "Flagged"], fontsize=7.5)
    axes[0].set_yticks([0, 1], ["No default", "Default"], rotation=90, va="center", fontsize=7.5)
    axes[0].set_title("(a) Confusion matrix"), axes[0].spines[:].set_visible(False), axes[0].tick_params(length=0)
    fpr, tpr, _ = roc_curve(mlp.actual_default, mlp.score)
    axes[1].plot(fpr, tpr, color=BLUE, label=f"MLP {evaluation['mlp']['test']['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], color=GREY, ls="--", lw=0.9)
    axes[1].plot(matrix[0, 1] / matrix[0].sum(), matrix[1, 1] / matrix[1].sum(), "o", color=RED, ms=5, label=f"Cutoff {CUTOFF:.3f}")
    axes[1].set(title="(b) ROC", xlabel="False-positive rate", ylabel="Recall"), axes[1].legend(frameon=False, fontsize=7.2)
    precision, recall, _ = precision_recall_curve(mlp.actual_default, mlp.score)
    # The first few thresholds rest on a handful of accounts, so start at 1% recall.
    keep = recall >= 0.01
    axes[2].plot(recall[keep], precision[keep], color=BLUE, label=f"MLP {evaluation['mlp']['test']['average_precision']:.3f}")
    axes[2].axhline(mlp.actual_default.mean(), color=GREY, ls="--", lw=0.9)
    axes[2].plot(evaluation["mlp"]["test"]["recall"], evaluation["mlp"]["test"]["precision"], "o", color=RED, ms=5)
    axes[2].set(title="(c) Precision-recall", xlabel="Recall", ylabel="Precision", ylim=(0, 1.02)), axes[2].legend(frameon=False, fontsize=7.2)
    for ax in axes[1:]:
        ax.tick_params(labelsize=7.5), ax.xaxis.label.set_size(8), ax.yaxis.label.set_size(8)
    fig.tight_layout()
    save(fig, "fig2_3_test.png")


def global_shap(values, raw, sample):
    values, inputs = values.loc[sample], canonicalize(raw.loc[sample, list(RAW_FEATURES)])
    order = values.abs().mean().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 4.2), sharey=True, gridspec_kw={"width_ratios": [1, 1.3]})
    protected = {"SEX", "AGE", "MARRIAGE"}
    axes[0].barh(range(23), order, color=["#d08a2e" if f in protected else BLUE for f in order.index])
    axes[0].set_yticks(range(23), [name(f) for f in order.index], fontsize=7.6)
    for i, v in enumerate(order):
        axes[0].text(v + 0.0015, i, f"{v:.3f}", va="center", fontsize=7, color=GREY)
    axes[0].set(title="(a) Mean absolute SHAP value", xlabel="Mean |SHAP value| (probability)"), axes[0].set_xlim(0, order.max() * 1.25)
    rng = np.random.default_rng(0)
    for i, field in enumerate(order.index):
        rank = inputs[field].rank(pct=True)
        points = axes[1].scatter(values[field], i + rng.uniform(-0.28, 0.28, len(values)), c=rank, cmap="coolwarm", s=5, lw=0)
    axes[1].axvline(0, color=GREY, lw=0.8)
    axes[1].set(title="(b) One dot per account", xlabel="SHAP value (change in probability)")
    bar = fig.colorbar(points, ax=axes[1], ticks=[0.05, 0.95], pad=0.02, aspect=35)
    bar.ax.set_yticklabels(["low", "high"], fontsize=7), bar.set_label("Field value (rank)", fontsize=7.5, labelpad=-8)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=7.5), ax.xaxis.label.set_size(8), ax.margins(y=0.01)
    fig.tight_layout()
    save(fig, "fig3_1_global.png")


def waterfalls(values, raw, base, scores, cases):
    fig, axes = plt.subplots(len(cases), 1, figsize=(6.1, 1.6 * len(cases)))
    for ax, (account, label) in zip(axes, cases):
        row = values.loc[account]
        fields = list(row.abs().nlargest(7).index)
        changes = np.r_[row[fields], row.drop(fields).sum()]
        edges = base + np.r_[0, changes.cumsum()]
        for i, change in enumerate(changes):
            ax.barh(i, change, left=edges[i], color=RED if change > 0 else BLUE, height=0.7)
            # Write to the left of the bar where a label on the right would sit on one of the vertical lines.
            span, right, left = np.ptp(np.r_[edges, CUTOFF]), max(edges[i], edges[i + 1]), min(edges[i], edges[i + 1])
            hit = any(right < line < right + 0.12 * span for line in (base, CUTOFF, scores[account])) and left - 0.12 * span > min(edges.min(), CUTOFF)
            ax.text(left - 0.008 * span if hit else right + 0.008 * span, i, f"{change:+.3f}", va="center", ha="right" if hit else "left", fontsize=7.6,
                    zorder=5, bbox={"fc": "white", "ec": "none", "pad": 0.6})
        ax.set_yticks(range(8), [f"{name(f)} = {int(raw.at[account, f]):,}" for f in fields] + ["Other 16 fields"], fontsize=7.4)
        ax.invert_yaxis()
        ax.axvline(base, color=GREY, ls=":", lw=1), ax.axvline(CUTOFF, color=NAVY, lw=1), ax.axvline(scores[account], color="#111111", ls="--", lw=1)
        low, high = min(edges.min(), CUTOFF), max(edges.max(), CUTOFF)
        ax.set_xlim(low - 0.05 * (high - low), high + 0.14 * (high - low)), ax.tick_params(axis="x", labelsize=7.4)
        ax.set_title(f"{label}: score {scores[account]:.3f}", loc="left")
    axes[-1].set_xlabel(f"Default probability.  Dotted: average {base:.3f}.  Solid: cutoff {CUTOFF:.3f}.  Dashed: account score.", fontsize=7.8)
    fig.tight_layout()
    save(fig, "fig3_2_local.png")


def explanation_quality(metrics, keep, summary, agreement):
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.3), gridspec_kw={"width_ratios": [1.5, 1.2, 0.8]})
    row = metrics.loc["KernelSHAP"].copy()
    # Sufficiency is best near zero, so the size of the gap is drawn.
    row["Sufficiency"], row["random_Sufficiency"] = keep["shap_largest_positive"]["mean_size"], keep["random"]["mean_size"]
    names = ("Comprehensiveness", "Sufficiency", "Sparseness")
    for k, (prefix, color, text) in enumerate((("", BLUE, "KernelSHAP"), ("random_", ORANGE, "Random ranking"))):
        heights = [row[prefix + n] for n in names]
        axes[0].bar(np.arange(3) + (k - 0.5) * 0.4, heights, 0.36, color=color, label=text)
        for i, h in enumerate(heights):
            axes[0].text(i + (k - 0.5) * 0.4, max(h, 0) + 0.012, f"{h:.2f}", ha="center", fontsize=7)
    axes[0].axhline(0, color=GREY, lw=0.8)
    axes[0].set_xticks(range(3), ["Comprehen-\nsiveness \u2191", "Sufficiency\ngap \u2193", "Sparseness\n\u2191"], fontsize=7)
    axes[0].set(title="(a) BEExAI scores", ylim=(0, 0.8)), axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    rows = summary.loc[summary.codes.eq("documented")]
    for k, (scenario, color, text) in enumerate((("A", ORANGE, "Sep only"), ("B", BLUE, "Aug and Sep"))):
        covered = rows.loc[rows.scenario.eq(scenario), "n_covered"].to_numpy()
        axes[1].bar(np.arange(3) + (k - 0.5) * 0.4, covered, 0.36, color=color, label=text)
        for i, c in enumerate(covered):
            axes[1].text(i + (k - 0.5) * 0.4, c + 1.5, str(c), ha="center", fontsize=7)
    axes[1].set_xticks(range(3), ["Field\nlimits", "+ zero-\npay rule", "+ statement\ncap"], fontsize=7)
    axes[1].set(title="(b) Customers with a flip", ylim=(0, 125), yticks=range(0, 101, 25))
    axes[1].legend(frameon=False, fontsize=7, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1, handletextpad=0.4)
    short = {"PAY_0": "Status Sep", "PAY_2": "Status Aug", "PAY_AMT1": "Paid Sep", "PAY_AMT2": "Paid Aug"}
    axes[2].barh([short[f] for f in agreement.index][::-1], agreement.to_numpy()[::-1], color=BLUE, height=0.65)
    for i, v in enumerate(agreement.to_numpy()[::-1]):
        axes[2].text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=7)
    axes[2].set(title="(c) Fields DiCE changed", xlim=(0, 78), xticks=[]), axes[2].spines["bottom"].set_visible(False)
    axes[2].tick_params(axis="y", labelsize=7.2, length=0), axes[0].tick_params(axis="y", labelsize=7), axes[1].tick_params(axis="y", labelsize=7)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig3_3_quality.png")


def appendix(evaluation):
    table = pd.read_csv(RESULTS / "calibration.csv")
    fig, ax = plt.subplots(figsize=(2.95, 1.75))
    ax.plot([0, 0.8], [0, 0.8], color=GREY, ls="--", lw=0.9), ax.plot(table.mean_score, table.observed, "o-", color=BLUE, ms=4)
    ax.axvline(CUTOFF, color=NAVY, lw=1), ax.text(CUTOFF + 0.01, 0.02, "cutoff", fontsize=7.5, color=NAVY)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed default rate")
    fig.tight_layout()
    save(fig, "figB_1_calibration.png")
    shape = pd.read_csv(RESULTS / "ebm_pay0_shape.csv")
    fig, ax = plt.subplots(figsize=(5.4, 1.75))
    effect = shape.term_log_odds_contribution
    ax.bar(shape.PAY_0.astype(str), effect, color=[RED if v > 0 else BLUE for v in effect], width=0.7)
    ax.axhline(0, color=GREY, lw=0.8)
    for i, (v, n) in enumerate(zip(effect, shape.training_bin_weight)):
        ax.text(i, max(v, 0) + 0.05, f"{v:+.2f}\n({n:,})", ha="center", fontsize=7)
    ax.set(xlabel="PAY_0 code (September repayment status)", ylabel="Log-odds of default", ylim=(-0.65, 2.7))
    fig.tight_layout()
    save(fig, "fig4_1_ebm.png")


def main():
    raw = load_data()[0].set_index("ID")
    evaluation = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    meta = json.loads((RESULTS / "xai_metadata.json").read_text(encoding="utf-8"))
    values = pd.read_csv(RESULTS / "shap_attributions_23.csv", index_col="ID")
    scores = pd.read_csv(RESULTS / "mlp_test_predictions.csv").set_index("ID").score
    sample = pd.read_csv(RESULTS / "explained_sample.csv").ID
    flips = pd.read_csv(RESULTS / "counterfactual_cases.csv")
    chosen = pd.read_csv(RESULTS / "counterfactual_display.csv")
    final = pd.read_csv(RESULTS / "counterfactual_flips.csv")
    final = final.loc[final.codes.eq("documented") & final.accounting_pass & final.statement_pass & final.scenario.eq("B")]
    simplest = final.sort_values(["n_changed_fields", "distance"]).groupby("ID").head(1).set_index("ID")
    agreement = pd.Series({f: 100 * simplest[f].ne(raw.loc[simplest.index, f]).mean()
                           for f in ("PAY_0", "PAY_2", "PAY_AMT1", "PAY_AMT2")})
    third = [i for i in values.index if i not in set(sample) | {9191, 25779}]
    missed = third[0] if third else 24664
    records = json.loads((RESULTS / "check_records.json").read_text(encoding="utf-8"))
    workflow(records["flags_held"] / records["flags"])
    flags = scores[scores >= CUTOFF]
    dashboard(values, raw, {"score": scores, "position": int((flags > scores[9191]).sum() + 1), "flags": len(flags), "cf": chosen.loc[chosen.ID.eq(9191)],
                            "precision": evaluation["mlp"]["test"]["precision"], "average": meta["base_value"]})
    exploratory(raw), training(), test_evaluation(evaluation), global_shap(values, raw, sample)
    waterfalls(values, raw, meta["base_value"], scores, [
        (9191, "Account 9191, correct flag (defaulted)"), (25779, "Account 25779, borderline false alarm"),
        (missed, f"Account {missed}, missed default")])
    explanation_quality(pd.read_csv(RESULTS / "beexai_metrics.csv").set_index("method"),
                        json.loads((RESULTS / "check_keep_six.json").read_text(encoding="utf-8")),
                        pd.read_csv(RESULTS / "counterfactual_summary.csv"), agreement)
    appendix(evaluation)


if __name__ == "__main__":
    main()
