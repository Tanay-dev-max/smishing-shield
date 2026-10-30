"""Research-rigor experiments for SMiShing Shield  (all numbers are MEASURED, nothing is hard-coded).

Run:  python train_models.py   (once)   then   python research_experiments.py     (~3-5 min)

Experiments
  E1  Statistical rigour      bootstrap 95% CI of F1 + Brier score for every model, McNemar test vs best
  E2  Feature / pipeline ablation   word vs char vs word+char, with / without anti-evasion normaliser,
                                    and a SHORTCUT CHECK (strip links & phone numbers from train+test)
  E3  Cross-lingual transfer  train on English only -> test on Hinglish / Hindi / Tamil / Tanglish
  E4  Cross-domain transfer   UCI -> India samples / multilingual set, and multilingual -> UCI
  E5  Leave-one-scenario-out  which scam / genuine message TYPES does the model fail on?
  E6  Adversarial robustness  6 evasion attacks x 3 defences (none / normaliser / adversarial training)
  E7  Fusion ablation         text-only vs + link evidence vs + red-flag rules (noisy-OR)
Outputs: results/research_*.csv, research_*.png, research_summary.json, RESEARCH_RESULTS.md
"""
import json
import random
import re
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score

from src.config import RESULTS_DIR
from src.data_loader import load_dataset, split
from src.features import make_pipeline
from src.fusion import fuse, verdict_from_risk
from src.preprocess import URL_RE
from src.url_analyzer import analyze_urls, risk_probability

warnings.filterwarnings("ignore")
RNG_SEED = 42
BLUE, ORANGE, GREEN, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
LANGS = ["en", "hinglish", "hi", "tanglish", "ta"]
LATIN = ["en", "hinglish", "tanglish"]
MD = []                                                   # lines for RESEARCH_RESULTS.md
SUMMARY = {}


def LR():
    return LogisticRegression(max_iter=3000, C=10, class_weight="balanced")


def fit(train, features="word+char", normalize=True):
    return make_pipeline(LR(), features, normalize).fit(train["message"].tolist(), train["label"].values)


def f1_(y, p):
    return f1_score(y, p, zero_division=0)


def md_table(title, df, note=""):
    MD.append(f"\n## {title}\n")
    if note:
        MD.append(note + "\n")
    MD.append(df.to_markdown(index=False, floatfmt=".3f") + "\n")


def style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / name, dpi=160, facecolor=SURFACE)
    plt.close(fig)


# ============================================================ E1 statistics
def e1_statistics():
    pr = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    models = [c[2:] for c in pr.columns if c.startswith("p_")]
    y = pr["label"].values
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.integers(0, len(pr), size=(1000, len(pr)))
    rows, preds = [], {m: (pr[f"p_{m}"].values >= 0.5).astype(int) for m in models}
    for m in models:
        p = preds[m]
        boots = [f1_(y[i], p[i]) for i in idx]
        rows.append({"Model": m, "F1": f1_(y, p), "F1_CI95_low": np.percentile(boots, 2.5),
                     "F1_CI95_high": np.percentile(boots, 97.5),
                     "Brier": brier_score_loss(y, pr[f"p_{m}"].values)})
    ci = pd.DataFrame(rows).sort_values("F1", ascending=False)
    best = ci.iloc[0]["Model"]
    sig = []
    for m in models:
        if m == best:
            continue
        a, b = preds[best] == y, preds[m] == y
        n01, n10 = int((a & ~b).sum()), int((~a & b).sum())          # best right/other wrong, and vice versa
        pval = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        sig.append({"Compared": f"{best} vs {m}", "best_only_correct": n01, "other_only_correct": n10,
                    "McNemar_p": pval, "significant_at_0.05": bool(pval < 0.05)})
    sig = pd.DataFrame(sig)
    ci.round(4).to_csv(RESULTS_DIR / "research_bootstrap_ci.csv", index=False)
    sig.round(5).to_csv(RESULTS_DIR / "research_significance.csv", index=False)
    md_table("E1. Bootstrap 95% confidence intervals (1000 resamples of the test set) and Brier score", ci,
             "Non-overlapping intervals = a real difference; overlapping = the models cannot be separated on this test set.")
    md_table("E1b. McNemar exact test: best model vs each other model", sig)
    SUMMARY["best_model"] = best
    SUMMARY["ci"] = ci.round(4).to_dict("records")
    SUMMARY["mcnemar"] = sig.round(5).to_dict("records")


# ============================================================ E2 ablation + shortcut check
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)|\b\d{10,}\b")


def strip_links(t):
    return re.sub(r"\s+", " ", PHONE_RE.sub(" ", URL_RE.sub(" ", t))).strip()


def e2_ablation(train, test):
    y = test["label"].values
    rows = []

    def run(name, features, normalize, tr_t=None, te_t=None):
        tr = train.copy()
        te = test.copy()
        if tr_t:
            tr["message"] = tr["message"].map(tr_t)
        if te_t:
            te["message"] = te["message"].map(te_t)
        pipe = fit(tr, features, normalize)
        p = pipe.predict(te["message"].tolist())
        row = {"Variant": name, "F1": f1_(y, p), "Precision": precision_score(y, p, zero_division=0),
               "Recall": recall_score(y, p, zero_division=0)}
        for lg in ("hi", "ta"):
            m = (te["lang"] == lg).values
            row[f"F1_{lg}"] = f1_(y[m], p[m])
        rows.append(row)

    run("word 1-2gram only", "word", True)
    run("char 2-5gram only", "char", True)
    run("word + char (deployed)", "word+char", True)
    run("word + char, no anti-evasion normaliser", "word+char", False)
    run("SHORTCUT CHECK: links & phone numbers removed (train + test)", "word+char", True, strip_links, strip_links)
    run("SHORTCUT CHECK: links removed from test only", "word+char", True, None, strip_links)
    # naive random split of the SAME data: shows how much template leakage would inflate the score
    from sklearn.model_selection import train_test_split
    full = pd.concat([train, test], ignore_index=True)
    rtr, rte = train_test_split(full, test_size=0.2, stratify=full["label"], random_state=RNG_SEED)
    pipe = fit(rtr)
    p = pipe.predict(rte["message"].tolist())
    ry = rte["label"].values
    row = {"Variant": "LEAKY: random split of the same data (not used)", "F1": f1_(ry, p),
           "Precision": precision_score(ry, p, zero_division=0), "Recall": recall_score(ry, p, zero_division=0)}
    for lg in ("hi", "ta"):
        m = (rte["lang"] == lg).values
        row[f"F1_{lg}"] = f1_(ry[m], p[m])
    rows.append(row)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RESULTS_DIR / "research_ablation.csv", index=False)
    md_table("E2. Ablation and shortcut check (Logistic Regression, same held-out test set)", df,
             "The SHORTCUT CHECK rows delete every URL / phone number: if F1 stays high the model is using the "
             "language of the message, not just 'has a link'.")
    SUMMARY["ablation"] = df.round(4).to_dict("records")

    fig, ax = plt.subplots(figsize=(9, 3.9), facecolor=SURFACE)
    style(ax, "x")
    d = df.iloc[::-1]
    cols = [ORANGE if ("SHORTCUT" in v or "LEAKY" in v) else BLUE for v in d.Variant]
    ax.barh(d.Variant.str.replace("SHORTCUT CHECK: ", "check: ").str.replace("LEAKY: ", "leaky: "), d.F1, color=cols, edgecolor=SURFACE, linewidth=2, height=0.7)
    for i, v in enumerate(d.F1):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, 1.08)
    ax.set_title("Ablation: what each design choice is worth (F1)", loc="left", color=INK, fontsize=12, pad=10)
    save(fig, "research_ablation.png")


# ============================================================ E3 cross-lingual
def e3_crosslingual(train, test):
    y = test["label"].values
    only_en = fit(train[train["lang"] == "en"])
    full = fit(train)
    rows = []
    for lg in LANGS:
        m = (test["lang"] == lg).values
        rows.append({"Language": lg,
                     "F1_trained_on_English_only": f1_(y[m], only_en.predict(test.loc[m, "message"].tolist())),
                     "F1_trained_on_all_languages": f1_(y[m], full.predict(test.loc[m, "message"].tolist())),
                     "n_test": int(m.sum())})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RESULTS_DIR / "research_crosslingual.csv", index=False)
    md_table("E3. Cross-lingual transfer (train on English only vs train on all languages)", df,
             "Scripts the model never saw (Hindi, Tamil) collapse - this is the case for multilingual training / "
             "multilingual transformers.")
    SUMMARY["crosslingual"] = df.round(4).to_dict("records")

    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    style(ax)
    x, w = np.arange(len(LANGS)), 0.38
    a = ax.bar(x - w / 2, df.F1_trained_on_English_only, w * 0.92, color=BLUE, edgecolor=SURFACE, linewidth=2,
               label="trained on English only")
    b = ax.bar(x + w / 2, df.F1_trained_on_all_languages, w * 0.92, color=ORANGE, edgecolor=SURFACE, linewidth=2,
               label="trained on all 5 languages")
    for bars in (a, b):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.2f}", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, ["English", "Hinglish", "Hindi", "Tanglish", "Tamil"], color=INK)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 (scam)", color=INK2, fontsize=9)
    ax.set_title("Cross-lingual transfer: a model trained on English fails on unseen scripts", loc="left",
                 color=INK, fontsize=12, pad=10)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.0))
    save(fig, "research_crosslingual.png")


# ============================================================ E4 cross-domain
def e4_crossdomain(df, train, test):
    uci = df[df.source == "uci"]
    india = df[df.source == "india"]
    ml = df[df.source.str.startswith("ml_")]
    uci_tr = train[train.source == "uci"]
    uci_te = test[test.source == "uci"]
    ml_tr = train[train.source.str.startswith("ml_")]
    ml_te = test[test.source.str.startswith("ml_")]
    rows = []

    def ev(train_name, tr, test_name, te):
        pipe = fit(tr)
        p = pipe.predict(te["message"].tolist())
        y = te["label"].values
        rows.append({"Train on": train_name, "Test on": test_name, "n_test": len(te),
                     "F1": f1_(y, p), "Scam_recall": recall_score(y, p, zero_division=0),
                     "Safe_recall": recall_score(y, p, pos_label=0, zero_division=0)})

    ev("UCI (English, real)", uci_tr, "UCI held-out (in-domain)", uci_te)
    ev("UCI (English, real)", uci_tr, "India-style English samples (78)", india)
    ev("UCI (English, real)", uci_tr, "Multilingual test (5 languages)", ml_te)
    ev("Multilingual synthetic", ml_tr, "Multilingual held-out scenarios (in-domain)", ml_te)
    ev("Multilingual synthetic", ml_tr, "UCI held-out (real English SMS)", uci_te)
    ev("UCI + India + multilingual (deployed)", train, "UCI held-out", uci_te)
    ev("UCI + India + multilingual (deployed)", train, "Multilingual held-out scenarios", ml_te)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RESULTS_DIR / "research_crossdomain.csv", index=False)
    md_table("E4. Cross-domain transfer (real English SMS vs synthetic multilingual messages)", out,
             "A model trained on one source and tested on the other shows how much each dataset teaches beyond itself. "
             "Caveat: the India/multilingual sets are author-written, so these numbers are indicative, not field accuracy.")
    SUMMARY["crossdomain"] = out.round(4).to_dict("records")


# ============================================================ E5 leave-one-scenario-out
def e5_scenarios(train, test, df):
    ml = df[df.source.str.startswith("ml_")]
    base_train = train[~train.source.str.startswith("ml_")]
    rows = []
    for sc in sorted(ml.scenario.unique()):
        te = ml[ml.scenario == sc]
        tr = pd.concat([base_train, ml[ml.scenario != sc]])
        pipe = fit(tr)
        p = pipe.predict(te["message"].tolist())
        lab = int(te.label.iloc[0])
        row = {"Scenario": sc, "Type": "scam" if lab else "genuine",
               "Correct": (p == lab).mean(), "n": len(te)}
        for lg in LANGS:
            m = (te["lang"] == lg).values
            row[lg] = (p[m] == lab).mean() if m.any() else np.nan
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["Type", "Correct"])
    out.round(4).to_csv(RESULTS_DIR / "research_leave_scenario_out.csv", index=False)
    md_table("E5. Leave-one-scenario-out: fraction classified correctly when this message type was NEVER seen in training", out,
             "Scam rows = recall (caught), genuine rows = specificity (not falsely flagged). Columns en..ta split the same number by language.")
    SUMMARY["leave_scenario_out"] = out.round(4).to_dict("records")

    fig, ax = plt.subplots(figsize=(9, 0.33 * len(out) + 1.6), facecolor=SURFACE)
    style(ax, "x")
    d = out.iloc[::-1]
    ax.barh(d.Scenario, d.Correct, color=[ORANGE if t == "scam" else GREEN for t in d.Type], edgecolor=SURFACE,
            linewidth=1.5, height=0.72)
    for i, v in enumerate(d.Correct):
        ax.text(v + 0.008, i, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1.1)
    ax.set_title("Leave-one-scenario-out: correct on a message type never seen in training", loc="left", color=INK,
                 fontsize=12, pad=10)
    h = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=GREEN)]
    ax.legend(h, ["scam (recall)", "genuine (not flagged)"], frameon=False, labelcolor=INK2, fontsize=9, loc="lower right")
    save(fig, "research_leave_scenario_out.png")


# ============================================================ E6 adversarial robustness
LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
HOMO = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "i": "і"}


def _per_word(text, fn, min_len=4):
    return re.sub(r"[A-Za-z]{%d,}" % min_len, lambda m: fn(m.group(0)), text)


def attack_leet(t, rng):
    return _per_word(t, lambda w: "".join(LEET.get(c.lower(), c) if rng.random() < 0.6 else c for c in w))


def attack_homoglyph(t, rng):
    return _per_word(t, lambda w: "".join(HOMO.get(c, c) if rng.random() < 0.6 else c for c in w), 3)


def attack_spacing(t, rng):
    return _per_word(t, lambda w: " ".join(w) if rng.random() < 0.6 else w, 5)


def attack_zerowidth(t, rng):
    return _per_word(t, lambda w: "".join(c + ("​" if rng.random() < 0.5 else "") for c in w), 4)


def attack_defang(t, rng):
    t = re.sub(r"https?", "hxxp", t, flags=re.I)
    return URL_RE.sub(lambda m: m.group(0).replace(".", "[.]"), t)


def attack_mixed(t, rng):
    fns = [attack_leet, attack_homoglyph, attack_spacing, attack_zerowidth]
    for f in rng.sample(fns, 2):
        t = f(t, rng)
    return attack_defang(t, rng)


ATTACKS = {"leetspeak": attack_leet, "homoglyphs": attack_homoglyph, "spaced letters": attack_spacing,
           "zero-width chars": attack_zerowidth, "defanged links": attack_defang, "mixed (2 + defang)": attack_mixed}


def e6_adversarial(train, test):
    scam_te = test[(test.label == 1) & (test.lang.isin(LATIN))]        # attacks target Latin-script text
    rng = random.Random(RNG_SEED)
    # adversarial training set: original + one attacked copy of every scam in train
    aug = train[train.label == 1].copy()
    aug["message"] = [rng.choice(list(ATTACKS.values()))(m, rng) for m in aug["message"]]
    train_adv = pd.concat([train, aug], ignore_index=True)

    undefended = fit(train, "word+char", normalize=False)
    normaliser = fit(train, "word+char", normalize=True)
    adv_trained = fit(train_adv, "word+char", normalize=False)
    both = fit(train_adv, "word+char", normalize=True)
    defences = {"no defence": undefended, "normaliser": normaliser, "adversarial training": adv_trained,
                "normaliser + adv. training": both}

    clean_f1 = {k: f1_(test.label.values, m.predict(test.message.tolist())) for k, m in defences.items()}
    rows = []
    for an, fn in ATTACKS.items():
        r = random.Random(RNG_SEED)
        attacked = [fn(m, r) for m in scam_te["message"]]
        row = {"Attack": an}
        for dn, model in defences.items():
            row[dn] = float((model.predict(attacked) == 1).mean())
        rows.append(row)
    row = {"Attack": "none (clean scams)"}
    for dn, model in defences.items():
        row[dn] = float((model.predict(scam_te["message"].tolist()) == 1).mean())
    rows.insert(0, row)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RESULTS_DIR / "research_adversarial.csv", index=False)
    cf = pd.DataFrame([{"Defence": k, "Clean_test_F1": v} for k, v in clean_f1.items()])
    cf.round(4).to_csv(RESULTS_DIR / "research_adversarial_clean_f1.csv", index=False)
    md_table(f"E6. Adversarial robustness: scam RECALL under evasion attacks (n = {len(scam_te)} Latin-script scam messages)",
             out, "Higher is better. 'Normaliser' = src/normalize.py undoes the trick before classification; "
                  "'adversarial training' = attacked copies of training scams added.")
    md_table("E6b. Cost of the defences on CLEAN data (overall F1 on the full test set)", cf)
    SUMMARY["adversarial"] = out.round(4).to_dict("records")
    SUMMARY["adversarial_clean_f1"] = cf.round(4).to_dict("records")

    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=SURFACE)
    style(ax)
    cols = [BLUE, ORANGE, GREEN, VIOLET]
    names = list(defences)
    x, w = np.arange(len(out)), 0.2
    for i, (dn, c) in enumerate(zip(names, cols)):
        bars = ax.bar(x + (i - 1.5) * w, out[dn], w * 0.92, color=c, edgecolor=SURFACE, linewidth=1.5, label=dn)
    ax.set_xticks(x, out.Attack, color=INK, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("scam recall", color=INK2, fontsize=9)
    ax.set_title("Evasion attacks vs defences (higher = scams still caught)", loc="left", color=INK, fontsize=12, pad=26)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, "research_adversarial.png")


# ============================================================ E7 fusion ablation
def e7_fusion(train, test):
    pipe = fit(train)
    p_text = pipe.predict_proba(test["message"].tolist())[:, 1]
    y = test["label"].values
    reps = [analyze_urls(m) for m in test["message"]]
    p_url = np.array([risk_probability(r) for r in reps])
    risk = np.array([fuse([("typed text", p, 1.0)], p_url=u)["risk"] for p, u in zip(p_text, p_url)])
    from src.signals import rule_risk
    p_rule = np.array([rule_risk(m)[0] for m in test["message"]])
    risk_r = np.array([fuse([("typed text", p, 1.0)], p_url=u, p_rule=r)["risk"] for p, u, r in zip(p_text, p_url, p_rule)])
    rows = []
    for name, score in (("text model only", p_text), ("text + link evidence (noisy-OR fusion)", risk),
                        ("text + link + red-flag rules (deployed)", risk_r)):
        pred = (score >= 0.5).astype(int)
        rows.append({"System": name, "F1": f1_(y, pred), "Precision": precision_score(y, pred, zero_division=0),
                     "Recall": recall_score(y, pred, zero_division=0),
                     "Brier": brier_score_loss(y, score)})
    flagged = np.array([verdict_from_risk(r) != "SAFE" for r in risk_r])
    rows.append({"System": "fusion, SUSPICIOUS counted as flagged", "F1": f1_(y, flagged.astype(int)),
                 "Precision": precision_score(y, flagged, zero_division=0),
                 "Recall": recall_score(y, flagged, zero_division=0), "Brier": np.nan})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RESULTS_DIR / "research_fusion.csv", index=False)
    md_table("E7. Fusion ablation (does adding link evidence and red-flag rules help?)", out,
             f"Red-flag rules fired on {int((p_rule > 0).sum())} of {len(p_rule)} test messages. Link evidence is rule-based; it can only help on messages that contain links. "
             "Image / voice / QR fusion cannot be scored on a labelled benchmark (none exists) - see multimodal_eval.py "
             "for the pipeline-robustness test.")
    SUMMARY["fusion"] = out.round(4).to_dict("records")

    # ---- E7b controlled "link swap" test: same genuine text, malicious vs legitimate link appended
    from build_multilingual_data import ham_link, scam_link
    ham = test[(test.label == 0) & (test.lang.isin(LATIN))]
    rows = []
    for tag, linkfn in (("genuine text + MALICIOUS link", scam_link), ("genuine text + LEGITIMATE link", ham_link)):
        msgs = [m + " " + linkfn() for m in ham["message"]]
        pt = pipe.predict_proba(msgs)[:, 1]
        rk = np.array([fuse([("typed text", p, 1.0)], p_url=risk_probability(analyze_urls(m)))["risk"]
                       for p, m in zip(pt, msgs)])
        for sysname, sc in (("text model only", pt), ("fusion (text + link)", rk)):
            rows.append({"Test": tag, "System": sysname, "flagged_SCAM_%": 100 * float((sc >= 0.5).mean()),
                         "flagged_SCAM_or_SUSPICIOUS_%": 100 * float((sc >= 0.3).mean()), "n": len(msgs)})
    ls = pd.DataFrame(rows)
    ls.round(2).to_csv(RESULTS_DIR / "research_fusion_linkswap.csv", index=False)
    md_table("E7b. Link-swap test: identical genuine text, malicious vs legitimate link appended", ls,
             "Where fusion earns its place: the text alone looks harmless, the link gives it away. The legitimate-link "
             "rows show the false-alarm cost.")
    SUMMARY["fusion_linkswap"] = ls.round(2).to_dict("records")


def main():
    df = load_dataset()
    train, test = split(df)
    print(f"train {len(train)} / test {len(test)}")
    for name, fn, args in [
        ("E1 statistics", e1_statistics, ()), ("E2 ablation", e2_ablation, (train, test)),
        ("E3 cross-lingual", e3_crosslingual, (train, test)), ("E4 cross-domain", e4_crossdomain, (df, train, test)),
        ("E5 leave-one-scenario-out", e5_scenarios, (train, test, df)), ("E6 adversarial", e6_adversarial, (train, test)),
        ("E7 fusion", e7_fusion, (train, test)),
    ]:
        print("running", name, "...", flush=True)
        fn(*args)
    (RESULTS_DIR / "research_summary.json").write_text(json.dumps(SUMMARY, indent=2, default=float))
    (RESULTS_DIR / "RESEARCH_RESULTS.md").write_text(
        "# SMiShing Shield - research results (auto-generated by research_experiments.py)\n" + "\n".join(MD),
        encoding="utf-8")
    print("done -> results/RESEARCH_RESULTS.md")


if __name__ == "__main__":
    main()
