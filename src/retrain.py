"""Learning from feedback, with a quality gate.

Users mark wrong verdicts in the web UI (POST /feedback). retrain() refits the deployed model on all training data
plus the feedback, then checks it on the hand-written challenge set. The new model replaces the old one only if
challenge accuracy does not drop by more than GATE (2 points). Every attempt is logged in results/retrain_log.csv.
"""
import datetime as dt
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from .config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from .data_loader import load_dataset
from .predictor import analyze_sources

FEEDBACK = DATA_DIR / "feedback.csv"
DEPLOYED = MODELS_DIR / "deployed_model.joblib"
GATE = 0.02
FEEDBACK_WEIGHT = 3          # each correction counts like 3 training messages


def add_feedback(text: str, label: str, shown: str = "") -> int:
    row = pd.DataFrame([{"time": dt.datetime.now().isoformat(timespec="seconds"), "label": label,
                         "message": text.strip(), "verdict_shown": shown}])
    row.to_csv(FEEDBACK, mode="a", header=not FEEDBACK.exists(), index=False, encoding="utf-8")
    return len(pd.read_csv(FEEDBACK))


def feedback_count() -> int:
    return len(pd.read_csv(FEEDBACK)) if FEEDBACK.exists() else 0


def challenge_accuracy(pipe) -> float:
    df = pd.read_csv(DATA_DIR / "challenge_set.csv")
    y = (df["label"] == "spam").values
    pred = np.array([analyze_sources(pipe, [(m, "typed text", None, "text")])["verdict"] == "SCAM" for m in df["message"]])
    return float((pred == y).mean())


def retrain() -> dict:
    base = load_dataset()
    texts, labels = base["message"].tolist(), base["label"].tolist()
    n_fb = 0
    if FEEDBACK.exists():
        fb = pd.read_csv(FEEDBACK).drop_duplicates(subset="message", keep="last")
        challenge = set(pd.read_csv(DATA_DIR / "challenge_set.csv")["message"])
        fb = fb[~fb["message"].isin(challenge)]               # never let the gate's own test leak into training
        n_fb = len(fb)
        for m, l in zip(fb["message"], fb["label"]):
            texts += [m] * FEEDBACK_WEIGHT
            labels += [1 if l == "scam" else 0] * FEEDBACK_WEIGHT
    old = joblib.load(DEPLOYED)
    new = clone(old).fit(texts, np.array(labels))
    acc_old, acc_new = challenge_accuracy(old), challenge_accuracy(new)
    accepted = acc_new >= acc_old - GATE
    if accepted:
        shutil.copy(DEPLOYED, MODELS_DIR / "deployed_model.previous.joblib")
        joblib.dump(new, DEPLOYED, compress=3)
    log = {"time": dt.datetime.now().isoformat(timespec="seconds"), "feedback_used": n_fb,
           "challenge_acc_before": round(acc_old, 4), "challenge_acc_after": round(acc_new, 4), "accepted": accepted}
    path = RESULTS_DIR / "retrain_log.csv"
    pd.DataFrame([log]).to_csv(path, mode="a", header=not path.exists(), index=False)
    return log
