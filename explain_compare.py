"""LIME vs SHAP - a small experiment on the deployed model.

For N correctly-flagged scam messages from the held-out test set we measure:
  * speed            - seconds per explanation
  * agreement        - Jaccard overlap of the top-5 scam words (do they agree?)
  * faithfulness     - drop in scam probability when each method's top-3 words are
                       deleted from the message (bigger drop = better explanation)

Run:  python explain_compare.py [N]      (default N = 40, needs train_models.py first)
Outputs: results/xai_comparison.csv, results/xai_summary.json, results/xai_example.png
"""
import json
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, RESULTS_DIR
from src.data_loader import load_dataset, split
from src.explainers import (deletion_drop, lime_explain, shap_explain, timed,
                            top_words)

LIME_C, SHAP_C = "#2a78d6", "#eb6834"      # validated categorical slots 1 & 2
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def main(n=40):
    pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    name = (MODELS_DIR / "best_model_name.txt").read_text().strip()
    _, test = split(load_dataset())
    scams = test[test.label == 1].copy()
    scams["p"] = pipe.predict_proba(scams["message"].tolist())[:, 1]
    scams = scams[scams.p >= 0.5].sample(min(n, (scams.p >= 0.5).sum()), random_state=42)   # mix of all languages
    print(f"Explaining {len(scams)} scam messages with LIME and SHAP on: {name}")

    rows, example = [], None
    for i, (_, r) in enumerate(scams.iterrows(), 1):
        text = r["message"]
        lime, t_l = timed(lime_explain, pipe, text)
        shp, t_s = timed(shap_explain, pipe, text)
        tl, ts = top_words(lime, 5), top_words(shp, 5)
        union = set(tl) | set(ts)
        jac = len(set(tl) & set(ts)) / len(union) if union else np.nan
        rows.append({
            "lang": r["lang"], "message": text[:90], "scam_prob": round(float(r["p"]), 3),
            "lime_top5": ", ".join(tl), "shap_top5": ", ".join(ts),
            "jaccard_top5": jac, "lime_time_s": t_l, "shap_time_s": t_s,
            "lime_drop_top3": deletion_drop(pipe, text, tl[:3]),
            "shap_drop_top3": deletion_drop(pipe, text, ts[:3]),
        })
        if example is None and len(lime) >= 5 and len(shp) >= 5 and text.isascii():   # Latin text -> default font
            example = (text, lime, shp)
        print(f"  [{i}/{len(scams)}] jaccard={jac:.2f}  lime={t_l:.2f}s shap={t_s:.2f}s")

    df = pd.DataFrame(rows)
    df.round(4).to_csv(RESULTS_DIR / "xai_comparison.csv", index=False)
    summary = {
        "model_explained": name, "n_messages": len(df),
        "mean_top5_agreement_jaccard": round(float(df.jaccard_top5.mean()), 3),
        "lime_mean_time_s": round(float(df.lime_time_s.mean()), 3),
        "shap_mean_time_s": round(float(df.shap_time_s.mean()), 3),
        "lime_mean_prob_drop_top3": round(float(df.lime_drop_top3.mean()), 3),
        "shap_mean_prob_drop_top3": round(float(df.shap_drop_top3.mean()), 3),
    }
    summary["by_language"] = {
        lg: {"n": int(len(g)), "jaccard_top5": round(float(g.jaccard_top5.mean()), 3),
             "lime_drop_top3": round(float(g.lime_drop_top3.mean()), 3),
             "shap_drop_top3": round(float(g.shap_drop_top3.mean()), 3)}
        for lg, g in df.groupby("lang")}
    summary["more_faithful_method"] = (
        "LIME" if summary["lime_mean_prob_drop_top3"] > summary["shap_mean_prob_drop_top3"] else "SHAP")
    summary["faster_method"] = "LIME" if summary["lime_mean_time_s"] < summary["shap_mean_time_s"] else "SHAP"
    (RESULTS_DIR / "xai_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))
    if example:
        plot_example(*example)


def plot_example(text, lime, shp, k=8):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, sharex=False)
    for ax, (title, pairs, color) in zip(axes, [("LIME", lime, LIME_C), ("SHAP", shp, SHAP_C)]):
        pairs = sorted(pairs, key=lambda p: abs(p[1]), reverse=True)[:k][::-1]
        words, vals = [p[0] for p in pairs], [p[1] for p in pairs]
        ax.set_facecolor(SURFACE)
        ax.barh(words, vals, color=color, edgecolor=SURFACE, linewidth=2, height=0.7)
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.tick_params(colors=INK2, length=0)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("<- pushes to SAFE      pushes to SCAM ->", color=INK2, fontsize=9)
    fig.suptitle("Same message, same model: " + (text[:95] + "..." if len(text) > 95 else text),
                 x=0.02, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "xai_example.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
