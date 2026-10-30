"""Train and compare 4 classical NLP models (+ transformer results if available).

Run:  python train_models.py
Outputs (results/ and models/):
    metrics.csv, metrics_by_language.csv, test_predictions.csv,
    metrics_bar.png, f1_by_language.png, confusion_matrices.png, best_model.joblib
Transformer results (XLM-R, MuRIL, ...) come from notebooks/transformers_colab.py and are merged
automatically when results/transformer_metrics.json exists.
"""
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from src.config import MODELS_DIR, RESULTS_DIR
from src.data_loader import load_dataset, split
from src.features import get_models, make_pipeline

LANGS = ["en", "hinglish", "hi", "tanglish", "ta"]
LANG_LABEL = {"en": "English", "hinglish": "Hinglish", "hi": "Hindi", "tanglish": "Tanglish", "ta": "Tamil"}
CLASSICAL_C, TRANSFORMER_C = "#2a78d6", "#6250d6"          # validated palette slots 1 and 5
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def scores(y, pred):
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred, zero_division=0), F1=f1_score(y, pred, zero_division=0))


def main():
    df = load_dataset()
    train, test = split(df)
    print(f"Dataset: {len(df)} messages ({df.label.sum()} scam / {(df.label == 0).sum()} safe) "
          f"| train {len(train)} / test {len(test)}")
    print("Sources:", df.source.value_counts().to_dict())
    print("Languages:", df.lang.value_counts().to_dict())

    X_tr, y_tr = train["message"].tolist(), train["label"].values
    X_te, y_te = test["message"].tolist(), test["label"].values
    india_mask = ((test["source"] == "india") & (test["label"] == 1)).values

    rows, lang_rows, cms, fitted = [], [], {}, {}
    preds = test[["message", "label", "lang", "source", "scenario"]].copy()
    for name, clf in get_models().items():
        pipe = make_pipeline(clf)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        preds[f"p_{name}"] = proba
        rows.append({"Model": name, "Family": "Classical", **scores(y_te, pred),
                     "India_Scam_Recall": float((pred[india_mask] == 1).mean()) if india_mask.any() else np.nan,
                     "Train_Time_s": train_time})
        for lg in LANGS:
            m = (test["lang"] == lg).values
            if m.any():
                lang_rows.append({"Model": name, "lang": lg, **scores(y_te[m], pred[m]), "n_test": int(m.sum())})
        cms[name] = confusion_matrix(y_te, pred)
        fitted[name] = pipe
        print(f"  {name:20s} acc={rows[-1]['Accuracy']:.4f} f1={rows[-1]['F1']:.4f} "
              f"recall={rows[-1]['Recall']:.4f} ({train_time:.1f}s)")

    # ---- transformer results from Colab (optional)
    tj = RESULTS_DIR / "transformer_metrics.json"
    if tj.exists():
        for name, m in json.loads(tj.read_text()).items():
            rows.append({"Model": name, "Family": "Transformer", "Accuracy": m["accuracy"],
                         "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                         "India_Scam_Recall": m.get("india_scam_recall", np.nan),
                         "Train_Time_s": m.get("train_time_s", np.nan)})
            for lg, s in m.get("by_lang", {}).items():
                lang_rows.append({"Model": name, "lang": lg, **{k: s[k.lower()] for k in
                                  ("Accuracy", "Precision", "Recall", "F1")}, "n_test": s.get("n", np.nan)})
            if "confusion_matrix" in m:
                cms[name] = np.array(m["confusion_matrix"])
            print(f"  {name} loaded from results/transformer_metrics.json")
        tp = RESULTS_DIR / "transformer_test_probs.csv"        # same row order as test.csv / this test split
        if tp.exists():
            probs = pd.read_csv(tp)
            if len(probs) == len(preds):
                for col in probs.columns:
                    preds[col] = probs[col].values
            else:
                print("  WARNING: transformer_test_probs.csv has a different length - re-export splits and retrain in Colab")

    metrics = pd.DataFrame(rows).round(4)
    by_lang = pd.DataFrame(lang_rows).round(4)
    metrics.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    by_lang.to_csv(RESULTS_DIR / "metrics_by_language.csv", index=False)
    preds.round(5).to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    classical = metrics[metrics.Family == "Classical"].sort_values(["F1", "Recall"], ascending=False)
    best_name = classical.iloc[0]["Model"]
    joblib.dump(fitted[best_name], MODELS_DIR / "best_model.joblib", compress=3)
    (MODELS_DIR / "best_model_name.txt").write_text(best_name)
    print(f"\nBest classical model: {best_name}  -> models/best_model.joblib")
    # Deployed model = the same pipeline refit on ALL data (train + test), so the
    # demo benefits from every scenario. All reported metrics still come from the held-out protocol above
    # (best_model.joblib); never quote accuracy from deployed_model.joblib, it has seen the test messages.
    from sklearn.base import clone
    full = load_dataset()
    final = clone(fitted[best_name]).fit(full["message"].tolist(), full["label"].values)
    joblib.dump(final, MODELS_DIR / "deployed_model.joblib", compress=3)
    print("Deployed model (refit on all data) -> models/deployed_model.joblib")
    print(metrics.to_string(index=False))
    print("\nF1 by language:\n", by_lang.pivot(index="Model", columns="lang", values="F1")
          .reindex(columns=[l for l in LANGS if l in by_lang.lang.unique()]).to_string())

    plot_ranking(metrics)
    plot_lang_heatmap(by_lang)
    plot_confusions(cms)


def _clean_ax(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, length=0)


def plot_ranking(metrics):
    d = metrics.sort_values("F1")
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(d) + 1.8), facecolor=SURFACE)
    _clean_ax(ax)
    cols = [TRANSFORMER_C if f == "Transformer" else CLASSICAL_C for f in d.Family]
    ax.barh(d.Model, d.F1, color=cols, edgecolor=SURFACE, linewidth=2, height=0.72)
    for y, v in enumerate(d.F1):
        ax.text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, 1.08)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("F1 on the held-out test set (unseen scam scenarios in 5 languages)", loc="left",
                 color=INK, fontsize=12, pad=12)
    ax.set_xlabel("F1 (scam class)", color=INK2, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASSICAL_C), plt.Rectangle((0, 0), 1, 1, color=TRANSFORMER_C)]
    ax.legend(handles, ["Classical (TF-IDF)", "Transformer (fine-tuned)"], frameon=False,
              labelcolor=INK2, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "metrics_bar.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_lang_heatmap(by_lang):
    pv = by_lang.pivot(index="Model", columns="lang", values="F1")
    pv = pv.reindex(columns=[l for l in LANGS if l in pv.columns])
    pv = pv.loc[pv.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(pv) + 2), facecolor=SURFACE)
    ax.imshow(pv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(pv.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11,
                color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(pv.columns)), [LANG_LABEL[c] for c in pv.columns], color=INK2)
    ax.set_yticks(range(len(pv)), pv.index, color=INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("F1 by language (darker = better)", loc="left", color=INK, fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "f1_by_language.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_confusions(cms):
    names = list(cms)
    cols = 2 if len(names) <= 4 else 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4 * rows), facecolor=SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, names):
        cm = cms[name]
        norm = cm / cm.sum(axis=1, keepdims=True)      # row-normalised colour (per true class)
        ax.imshow(norm, cmap=plt.cm.Blues, vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}\n({norm[i, j]:.1%})", ha="center", va="center", fontsize=12,
                    color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], ["Safe", "Scam"], color=INK2)
        ax.set_yticks([0, 1], ["Safe", "Scam"], color=INK2)
        ax.set_xlabel("Predicted", color=INK2)
        ax.set_ylabel("Actual", color=INK2)
        ax.set_title(name, color=INK, fontsize=11, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
