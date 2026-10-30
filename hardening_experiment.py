"""Hardening experiment: fixing false alarms on genuine official notices, and what it costs.

Trigger: a real genuine message ("Dear Investor, this message is sent on behalf of MFs serviced by CAMS. We request you
to participate in the Vigilance Awareness Week ... e-pledge ... https://pledge.mygov.in/cvc/") was flagged as SCAM (91%)
by the benchmark model. The link check rated the link Low risk, so the text model was at fault: its genuine training
messages were short alerts, so it had learned "formal tone + link + request = scam".

Fix: add genuine official-notice templates (data/official_notices.csv). Three notice types are used for training
(mf_statement, awareness, tax_ack); two are HELD OUT (policy_renewal, epf_update) to test whether the fix generalises.

Compares, for Logistic Regression with identical features:
  baseline  = benchmark training data only
  hardened  = benchmark training data + 3 official-notice scenarios
Run:  python hardening_experiment.py        -> results/hardening.csv, results/HARDENING_RESULTS.md
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src.config import RESULTS_DIR
from src.data_loader import load_dataset, split
from src.features import get_models, make_pipeline

TRAIN_NOTICES = {"mf_statement", "awareness", "tax_ack"}
HELD_NOTICES = {"policy_renewal", "epf_update"}
UNSEEN_SCAM = {"sim_block", "tax_refund", "digital_arrest"}
REAL_MESSAGE = ("Dear Investor, this message is sent on behalf of MFs serviced by CAMS. We request you to participate in "
                "the Vigilance Awareness Week 2026 for “Probity for Prosperity”. by taking e-pledge on CVC website "
                "https://pledge.mygov.in/cvc/ - CAMS")


def fit(texts, y):
    return make_pipeline(get_models()["Logistic Regression"]).fit(list(texts), np.asarray(y))


def main():
    train, test = split(load_dataset())
    notices = load_dataset(include_notices=True)
    notices = notices[notices["scenario"].isin(TRAIN_NOTICES | HELD_NOTICES)]
    n_train, n_held = notices[notices.scenario.isin(TRAIN_NOTICES)], notices[notices.scenario.isin(HELD_NOTICES)]

    systems = {"baseline (benchmark data only)": train,
               "hardened (+ 3 official-notice types)": pd.concat([train, n_train], ignore_index=True)}
    rows = []
    for name, tr in systems.items():
        pipe = fit(tr["message"], tr["label"])
        p = pipe.predict_proba(test["message"].tolist())[:, 1]
        pred, y = (p >= 0.5).astype(int), test["label"].values
        unseen = test["scenario"].isin(UNSEEN_SCAM).values
        held_p = pipe.predict_proba(n_held["message"].tolist())[:, 1]
        rows.append({
            "System": name,
            "F1": f1_score(y, pred), "Precision": precision_score(y, pred), "Recall": recall_score(y, pred),
            "Recall_on_unseen_scam_types": float((pred[unseen] == 1).mean()),
            "Unseen_official_notices_correct": float((held_p < 0.5).mean()),
            "Real_CAMS_message_scam_prob": float(pipe.predict_proba([REAL_MESSAGE])[0, 1]),
            "n_train": len(tr),
        })
    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS_DIR / "hardening.csv", index=False)
    md = ("# Hardening experiment: genuine official notices\n\n"
          f"Test set: the standard benchmark test ({len(test)} messages). Unseen notice test: {len(n_held)} genuine "
          f"messages of types never used in training ({', '.join(sorted(HELD_NOTICES))}). 'Unseen scam types' are "
          f"{', '.join(sorted(UNSEEN_SCAM))}.\n\n" + out.to_markdown(index=False) + "\n")
    (RESULTS_DIR / "HARDENING_RESULTS.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
