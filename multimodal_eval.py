"""Multimodal pipeline robustness test: screenshots (OCR) and QR codes.

Run:  python multimodal_eval.py          (needs Tesseract + opencv-python; ~2-4 min)

What is measured (all real, nothing hard-coded)
  M1  OCR -> classifier   Latin-script test messages are rendered as chat screenshots, degraded
                          (JPEG, blur, low-res, noise) and sent through OCR + the deployed classifier.
                          Reported: F1 on OCR text vs F1 on the original text, OCR word accuracy and
                          confidence, and F1 after confidence-aware fusion.
  M2  QR / quishing       QR codes (phishing link, legit link, UPI pay-request, UPI plain, plain text)
                          are embedded in screenshots, degraded, decoded and risk-scored.
NOT measured here: Hindi / Tamil OCR (needs the hin / tam Tesseract language packs) and voice notes
(needs a Whisper model download).  Those paths are implemented but untested in this environment.
"""
import difflib
import random

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import MODELS_DIR, RESULTS_DIR
from src.data_loader import load_dataset, split
from src.fusion import UNREADABLE_BELOW, fuse, reliability
from src.ocr_module import extract_with_confidence
from src.qr_module import analyze_qr
from src.synth_images import CONDITIONS, degrade, make_qr, render_chat
from src.url_analyzer import analyze_urls, risk_probability

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
N_PER_CLASS = 60


def word_acc(ref, hyp):
    hyp = hyp.replace("Unknown sender", "", 1)           # chat header drawn by render_chat, not part of the message
    a, b = ref.lower().split(), hyp.lower().split()
    return difflib.SequenceMatcher(None, a, b).ratio()


def m1_ocr(pipe, test):
    rng = random.Random(42)
    pool = test[test.lang.isin(["en", "hinglish", "tanglish"]) & (test.message.str.len() < 220)]
    sample = pd.concat([pool[pool.label == 1].sample(N_PER_CLASS, random_state=1),
                        pool[pool.label == 0].sample(N_PER_CLASS, random_state=1)]).reset_index(drop=True)
    y = sample.label.values
    p_orig = pipe.predict_proba(sample.message.tolist())[:, 1]
    base_f1 = f1_score(y, (p_orig >= 0.5).astype(int))
    rows = []
    for cond in CONDITIONS:
        p_ocr, accs, confs, p_fused = [], [], [], []
        for msg, p0 in zip(sample.message, p_orig):
            img = degrade(render_chat(msg), cond, rng)
            res = extract_with_confidence(img)
            p = float(pipe.predict_proba([res["text"] or "empty"])[0][1])
            p_ocr.append(p)
            accs.append(word_acc(msg, res["text"]))
            confs.append(res["confidence"])
            rel = reliability(res["confidence"], "image")
            rep = analyze_urls(res["text"])
            p_fused.append(fuse([("screenshot", p, rel)], p_url=risk_probability(rep))["risk"])
        p_ocr, p_fused = np.array(p_ocr), np.array(p_fused)
        rows.append({"Condition": cond, "OCR_word_accuracy": np.mean(accs), "OCR_confidence": np.mean(confs),
                     "F1_on_OCR_text": f1_score(y, (p_ocr >= 0.5).astype(int)),
                     "F1_original_text": base_f1,
                     "F1_after_fusion": f1_score(y, (p_fused >= 0.5).astype(int)),
                     "verdict_flip_%": 100 * float(((p_ocr >= 0.5) != (p_orig >= 0.5)).mean()),
                     "unreadable_%": 100 * float((np.array(confs) < UNREADABLE_BELOW).mean())})
        print(f"  {cond:10s} word-acc={rows[-1]['OCR_word_accuracy']:.3f} conf={rows[-1]['OCR_confidence']:.2f} "
              f"F1={rows[-1]['F1_on_OCR_text']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RESULTS_DIR / "multimodal_ocr.csv", index=False)
    return df


QR_CASES = {
    "phishing link": lambda r: f"http://{r.choice(['sbi','hdfc','paytm'])}-{r.choice(['kyc','verify'])}.{r.choice(['xyz','top','tk'])}/login",
    "legitimate link": lambda r: r.choice(["https://www.amazon.in/orders", "https://www.irctc.co.in", "https://paytm.com/bills"]),
    "UPI pay-request (with amount)": lambda r: f"upi://pay?pa=refund{r.randint(100, 999)}@okbank&pn=Refund%20Desk&am={r.choice([1, 99, 4999])}&cu=INR",
    "UPI plain (no amount)": lambda r: f"upi://pay?pa=shop{r.randint(100, 999)}@okaxis&pn=Corner%20Store&cu=INR",
}


def m2_qr():
    rng = random.Random(7)
    rows = []
    for name, gen in QR_CASES.items():
        for cond in ("clean", "jpeg_q30", "blur", "low_res", "low_res_x4", "rotated"):
            ok, risks = 0, []
            n = 20
            for _ in range(n):
                payload = gen(rng)
                img = render_chat("Scan this QR code to continue.", qr=make_qr(payload))
                res = analyze_qr(degrade(img, cond, rng))
                ok += res["found"] and res["payloads"][0] == payload
                risks.append(res["risk"] if res["found"] else np.nan)
            rows.append({"QR type": name, "Condition": cond, "decoded_%": 100 * ok / n,
                         "mean_risk": float(np.nanmean(risks)) if not np.all(np.isnan(risks)) else np.nan, "n": n})
        print(f"  QR {name}", flush=True)
    df = pd.DataFrame(rows)
    df.round(3).to_csv(RESULTS_DIR / "multimodal_qr.csv", index=False)
    return df


def plot(ocr):
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    x, w = np.arange(len(ocr)), 0.38
    a = ax.bar(x - w / 2, ocr.F1_on_OCR_text, w * 0.92, color=BLUE, edgecolor=SURFACE, linewidth=2, label="F1 on OCR text")
    b = ax.bar(x + w / 2, ocr.OCR_word_accuracy, w * 0.92, color=ORANGE, edgecolor=SURFACE, linewidth=2,
               label="OCR word accuracy")
    for bars in (a, b):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.012, f"{r.get_height():.2f}", ha="center",
                    fontsize=9, color=INK)
    ax.axhline(float(ocr.F1_original_text.iloc[0]), color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(ocr) - 0.5, float(ocr.F1_original_text.iloc[0]) + 0.015, "F1 on original text",
            ha="right", fontsize=8.5, color=INK2)
    ax.set_xticks(x, ocr.Condition, color=INK)
    ax.set_ylim(0, 1.12)
    ax.set_title("Screenshot pipeline under image degradation", loc="left", color=INK, fontsize=12, pad=26)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "multimodal_ocr.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    _, test = split(load_dataset())
    print("M1: OCR robustness ...", flush=True)
    ocr = m1_ocr(pipe, test)
    print("M2: QR / quishing ...", flush=True)
    qr = m2_qr()
    plot(ocr)
    md = ["# Multimodal pipeline results (auto-generated by multimodal_eval.py)\n",
          "## M1. Screenshot -> OCR -> classifier\n", ocr.to_markdown(index=False, floatfmt=".3f"),
          "\n\n## M2. QR / quishing detection\n", qr.to_markdown(index=False, floatfmt=".2f"),
          "\n\nNot measured here: Hindi / Tamil OCR (needs Tesseract hin/tam packs) and voice notes (needs Whisper model).\n"]
    (RESULTS_DIR / "MULTIMODAL_RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("done -> results/MULTIMODAL_RESULTS.md")


if __name__ == "__main__":
    main()
