"""Score the deployed system on data/challenge_set.csv (hand-written, never trained on).

Scores the FULL pipeline the user sees (text model + link evidence, fused), plus the text model alone.
Run:  python evaluate_challenge.py [--model models/xxx.joblib] [--tag name]
Writes results/challenge_summary.csv (one row per tag) and results/challenge_predictions_<tag>.csv
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from src.predictor import analyze_sources


def score(pipe, df):
    rows = []
    for msg in df["message"]:
        r = analyze_sources(pipe, [(msg, "typed text", None, "text")])
        rows.append({"text_prob": r["scam_probability"], "risk": r["risk"], "verdict": r["verdict"]})
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    y = (out["label"] == "spam").astype(int).values
    flag = (out["verdict"] == "SCAM").astype(int).values
    text_flag = (out["text_prob"] >= 0.5).astype(int).values
    summary = {
        "n": len(out),
        "accuracy": float((flag == y).mean()),
        "F1": float(f1_score(y, flag)),
        "scams_caught": float(flag[y == 1].mean()),
        "genuine_passed": float(1 - flag[y == 0].mean()),
        "genuine_marked_SAFE": float((out.loc[y == 0, "verdict"] == "SAFE").mean()),
        "text_only_accuracy": float((text_flag == y).mean()),
        "accuracy_non_english": float((flag == y)[(out["lang"] != "en").values].mean()),
    }
    return out, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS_DIR / "deployed_model.joblib"))
    ap.add_argument("--tag", default="current")
    a = ap.parse_args()
    df = pd.read_csv(DATA_DIR / "challenge_set.csv")
    out, s = score(joblib.load(a.model), df)
    out.to_csv(RESULTS_DIR / f"challenge_predictions_{a.tag}.csv", index=False)
    path = RESULTS_DIR / "challenge_summary.csv"
    prev = pd.read_csv(path) if path.exists() else pd.DataFrame()
    prev = prev[prev.get("tag", pd.Series(dtype=str)) != a.tag] if len(prev) else prev
    row = pd.DataFrame([{"tag": a.tag, **{k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}}])
    pd.concat([prev, row], ignore_index=True).to_csv(path, index=False)
    print(a.tag, s)
    wrong = out[(out["verdict"] == "SCAM") != (out["label"] == "spam")]
    print(f"\n{len(wrong)} wrong:")
    for _, r in wrong.iterrows():
        print(f"  [{r.label:4s} {r.lang:8s} {r.kind:12s}] {r.verdict:10s} risk={r.risk:.2f}  {r.message[:90]}")


if __name__ == "__main__":
    main()
