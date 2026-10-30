"""Load the trained model(s) and produce a multimodal verdict."""
import joblib
import numpy as np

from .config import MODELS_DIR
from .fusion import UNREADABLE_BELOW, fuse, reliability
from .lang import LANG_NAMES, detect_language
from .url_analyzer import analyze_urls, risk_probability


class HFTextClassifier:
    """Wrap a fine-tuned transformer folder so it exposes predict_proba(list[str]).

    That makes LIME / SHAP / the app treat it exactly like a sklearn pipeline.
    (XLM-RoBERTa, MuRIL, multilingual DistilBERT ... all work: they are standard HF sequence classifiers.)
    """

    def __init__(self, folder):
        from transformers import pipeline

        self._pipe = pipeline(
            "text-classification", model=str(folder), tokenizer=str(folder),
            top_k=None, truncation=True, max_length=128,
        )

    def predict_proba(self, texts):
        out = self._pipe(list(texts), batch_size=32)
        probs = []
        for row in out:
            scores = {d["label"]: d["score"] for d in row}
            scam = scores.get("LABEL_1", scores.get("scam", 0.0))
            probs.append([1.0 - scam, scam])
        return np.array(probs)


def available_models():
    """Map display name -> loader callable for every model found on disk."""
    found = {}
    best = MODELS_DIR / "best_model.joblib"
    name_file = MODELS_DIR / "best_model_name.txt"
    label = name_file.read_text().strip() if name_file.exists() else "best classical model"
    deployed = MODELS_DIR / "deployed_model.joblib"
    if deployed.exists():          # first = default for the API / UI; same pipeline refit on ALL data
        found[f"{label} (refit on all data)"] = lambda p=deployed: joblib.load(p)
    if best.exists():
        found[f"{label} (best classical)"] = lambda p=best: joblib.load(p)
    tdir = MODELS_DIR / "transformers"
    if tdir.exists():
        for sub in sorted(tdir.iterdir()):
            if (sub / "config.json").exists():
                found[f"{sub.name} (fine-tuned transformer)"] = lambda p=sub: HFTextClassifier(p)
    old = MODELS_DIR / "distilbert"               # backwards compatibility with the first version
    if (old / "config.json").exists():
        found["DistilBERT (fine-tuned)"] = lambda p=old: HFTextClassifier(p)
    return found


def analyze(pipe, text: str, source: str = "typed text", extraction_conf=None, kind: str = "text",
            qr: dict | None = None) -> dict:
    """Single-source analysis (text, OCR text or transcript) + optional QR result -> fused verdict."""
    return analyze_sources(pipe, [(text, source, extraction_conf, kind)], qr=qr)


def analyze_sources(pipe, sources, qr: dict | None = None, use_rules: bool = True) -> dict:
    """sources: list of (text, name, extraction_confidence, kind) with kind in {text,image,audio}."""
    signals, urls_text, low_conf = [], [], []
    first_prob, first_text = None, ""
    for text, name, conf, kind in sources:
        if not text or not text.strip():
            continue
        p = float(pipe.predict_proba([text])[0][1])
        signals.append((name, p, reliability(conf, kind)))
        if conf is not None and kind != "text" and conf < UNREADABLE_BELOW:
            low_conf.append(name)
        urls_text.append(text)
        if first_prob is None:
            first_prob, first_text = p, text
    url_report = analyze_urls(" ".join(urls_text))
    p_url = risk_probability(url_report)
    p_qr = qr["risk"] if qr else 0.0
    from .signals import flags, rule_risk
    joined = " ".join(urls_text)
    p_rule, rule_reasons = rule_risk(joined) if use_rules else (0.0, [])
    fused = fuse(signals, p_url=p_url, p_qr=p_qr, p_rule=p_rule)
    verdict = fused["verdict"]
    if verdict == "SAFE" and low_conf:       # never reassure the user on text we could barely read
        verdict = "UNCERTAIN"
        fused["warnings"].append("The " + " / ".join(low_conf) + " could not be read reliably (blurry or noisy). "
                                 "No scam signal was found, but this is NOT a 'safe' result - retake the screenshot or type the text.")
    lang = detect_language(first_text) if first_text else "en"
    return {
        "verdict": verdict, "risk": fused["risk"],
        "scam_probability": first_prob if first_prob is not None else 0.0,   # text-model probability
        "url_report": url_report, "qr": qr, "evidence": fused["evidence"], "warnings": fused["warnings"],
        "red_flags": flags(joined)[0] if joined else [], "green_flags": flags(joined)[1] if joined else [],
        "rule_reasons": rule_reasons,
        "language": lang, "language_name": LANG_NAMES[lang],
    }
