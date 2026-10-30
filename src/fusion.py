"""Multimodal risk fusion: text + link + QR (+ extraction reliability) -> ONE risk score.

Each modality yields a probability that the message is a scam:
    text model   p_text   (typed text, OCR text from a screenshot, or a voice-note transcript)
    link check   p_url    (rule-based URL analysis of any link in the text)
    QR check     p_qr     (decoded QR payload: link or UPI payment request)

1. Reliability.  Text read from an image / audio can be wrong.  If the extractor reports low confidence
   the text probability is shrunk towards a neutral prior (rather than towards 0 = "safe"):
       p_eff = rel * p_text + (1 - rel) * PRIOR            rel = 1.0 for typed text
2. Combination (noisy-OR).  Independent red flags accumulate:
       risk = 1 - (1 - p_eff) * (1 - p_url) * (1 - p_qr)
   A single strong signal (e.g. a lookalike bank link, or a UPI "pay" QR) is enough to flag a
   message; several weak signals add up.  Every term is returned in `evidence`, so the UI can say
   WHICH modality pushed the verdict (modality-level explainability).
Design choice, not a trained model: no labelled multimodal scam dataset exists, so the fusion rule is
transparent and ablated against text-only in research_experiments.py.
"""
import numpy as np

PRIOR = 0.25
SCAM_T, SUSPICIOUS_T = 0.50, 0.30
UNREADABLE_BELOW = 0.40            # extractor confidence under which we refuse to call anything SAFE


def reliability(confidence, kind="text"):
    """Map an extractor confidence (0-1) to a weight in [0.3, 1]."""
    if confidence is None or kind == "text":
        return 1.0
    lo, span = (0.20, 0.45) if kind == "image" else (0.30, 0.45)   # image values set against the stress test in multimodal_eval.py
    return float(np.clip((confidence - lo) / span, 0.3, 1.0))


def verdict_from_risk(risk: float) -> str:
    return "SCAM" if risk >= SCAM_T else "SUSPICIOUS" if risk >= SUSPICIOUS_T else "SAFE"


def fuse(text_signals, p_url=0.0, p_qr=0.0, p_rule=0.0):
    """text_signals: list of (source_name, p_text, reliability). Returns dict(risk, verdict, evidence, warnings)."""
    evidence, warnings = [], []
    eff = []
    for name, p, rel in text_signals:
        p_eff = rel * p + (1 - rel) * PRIOR
        eff.append(p_eff)
        evidence.append({"signal": f"Text model ({name})", "raw": float(p), "weight": float(rel), "used": float(p_eff)})
        if rel < 0.6:
            warnings.append(f"Low extraction confidence for {name}: the text may be misread, so its influence "
                            f"was reduced. Check / edit the text and re-run.")
    p_text = max(eff) if eff else 0.0          # sources usually repeat the same content -> take the max
    if p_url > 0:
        evidence.append({"signal": "Link analysis", "raw": float(p_url), "weight": 1.0, "used": float(p_url)})
    if p_qr > 0:
        evidence.append({"signal": "QR code", "raw": float(p_qr), "weight": 1.0, "used": float(p_qr)})
    if p_rule > 0:
        evidence.append({"signal": "Red-flag rules", "raw": float(p_rule), "weight": 1.0, "used": float(p_rule)})
    risk = 1.0 - (1.0 - p_text) * (1.0 - p_url) * (1.0 - p_qr) * (1.0 - p_rule)
    return {"risk": float(risk), "verdict": verdict_from_risk(risk), "evidence": evidence, "warnings": warnings}
