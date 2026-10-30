"""LIME and SHAP explanations on RAW text for any pipeline with predict_proba.

Both methods are model-agnostic and explain the probability of the SCAM class,
so their outputs can be compared fairly (see explain_compare.py).
"""
import re
import time
from html import escape

import numpy as np

# Unicode-safe tokenisation: split on whitespace / punctuation only.  A plain \w+ would cut Hindi and Tamil
# words at every vowel sign (matra), because combining marks are not "word" characters in Python's re.
SPLIT = r"[\s,.;:!?()\[\]\"'\u0964\u0965\-/|]+"
_WORD = re.compile(r"[^\s,.;:!?()\[\]\"'\u0964\u0965\-/|]+")
_shap_cache = {}


def _scam_proba(pipe):
    return lambda texts: pipe.predict_proba(list(texts))[:, 1]


# ---------------------------------------------------------------- LIME
def lime_explain(pipe, text, num_features=10, num_samples=1000):
    """Return [(word, weight)] - positive weight pushes towards SCAM."""
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(class_names=["safe", "scam"], random_state=42, split_expression=SPLIT)
    exp = explainer.explain_instance(
        text, pipe.predict_proba, num_features=num_features,
        num_samples=num_samples, labels=(1,),
    )
    return [(str(w), float(v)) for w, v in exp.as_list(label=1)]


# ---------------------------------------------------------------- SHAP
def shap_explain(pipe, text, max_evals=400):
    """Return [(word, shap_value)] - positive value pushes towards SCAM."""
    import shap

    key = id(pipe)
    if key not in _shap_cache:
        masker = shap.maskers.Text(SPLIT)
        _shap_cache[key] = shap.Explainer(_scam_proba(pipe), masker)
    explainer = _shap_cache[key]

    n_tokens = len(_WORD.findall(text))
    max_evals = max(max_evals, 4 * n_tokens + 10)
    sv = explainer([text], max_evals=max_evals, silent=True)
    out = []
    for tok, val in zip(sv.data[0], sv.values[0]):
        m = _WORD.search(str(tok))          # SHAP tokens carry trailing punctuation ("karen:") - strip it
        if m:
            out.append((m.group(0), float(val)))
    return out


# ---------------------------------------------------------------- helpers
def top_words(pairs, k=5):
    """Lower-cased words with the largest positive (scam-driving) weight."""
    pos = sorted([p for p in pairs if p[1] > 0], key=lambda p: -p[1])
    seen, out = set(), []
    for w, _ in pos:
        wl = w.lower()
        if wl not in seen:
            seen.add(wl)
            out.append(wl)
        if len(out) == k:
            break
    return out


def remove_words(text, words):
    words = {w.lower() for w in words}
    return _WORD.sub(lambda m: "" if m.group(0).lower() in words else m.group(0), text)


def deletion_drop(pipe, text, words):
    """Drop in scam probability after deleting `words` (bigger = more faithful)."""
    base = pipe.predict_proba([text])[0][1]
    after = pipe.predict_proba([remove_words(text, words)])[0][1]
    return float(base - after)


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def highlight_html(text, pairs):
    """Inline HTML: red = pushes towards scam, green = pushes towards safe."""
    weights = {}
    for w, v in pairs:
        weights[w.lower()] = weights.get(w.lower(), 0.0) + v
    scale = max((abs(v) for v in weights.values()), default=0.0) or 1.0

    parts = []
    for tok in re.split(f"({SPLIT})", text):
        v = weights.get(tok.lower())
        if v is None or not _WORD.search(tok):
            parts.append(escape(tok))
            continue
        a = min(0.85, 0.2 + 0.65 * abs(v) / scale)
        rgb = "230,57,70" if v > 0 else "42,157,143"
        parts.append(
            f'<span style="background:rgba({rgb},{a:.2f});padding:1px 3px;'
            f'border-radius:4px" title="{v:+.3f}">{escape(tok)}</span>'
        )
    return '<div style="line-height:2;font-size:1.05rem">' + "".join(parts) + "</div>"
