"""Text cleaning (the NLP preprocessing stage) - multilingual.

clean_text() is the `preprocessor` inside the TF-IDF vectorizers, so every saved pipeline
accepts RAW text (this is what lets LIME / SHAP perturb the original message).

Steps: anti-evasion normalisation -> lower-case -> replace links, phone numbers, masked account numbers,
UPI IDs and reference numbers by TYPED tokens -> mask remaining digits -> keep letters of ANY script
(Latin, Devanagari, Tamil ...) plus their combining marks.

Typed tokens matter. A genuine bank alert says "call 1800-123-4567" (toll-free) and "A/c XXXXX1234" (masked);
a fake one says "call 9876543210" (a private mobile). Earlier versions turned all of these into one
"phonetoken", so the model could not tell them apart.
"""
import re
import unicodedata

from .domains import classify_url
from .normalize import normalize

_TLDS = (
    "com|in|net|org|xyz|top|tk|ml|ga|cf|gq|click|link|info|co|me|cc|ly|site|"
    "online|app|live|icu|buzz|club|shop|store"
)

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+"
    r"|\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|is\.gd|cutt\.ly|rb\.gy|shorturl\.at)/\S+"
    rf"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:{_TLDS})\b(?:/\S*)?)",
    re.IGNORECASE,
)


_EMAIL_RE = re.compile(r"\b[\w.+\-]+@[\w\-]+\.[\w.\-]+\b")
_UPI_RE = re.compile(r"\b[\w.\-]{2,}@[a-zA-Z]{2,15}\b")                          # name@okaxis, help.pay@ybl
_MASKED_RE = re.compile(r"(?<![a-z])(?:\d{0,4}[x*]{2,}\d{2,6}|[x*]+\d{3,6}|[x*]{3,})(?![a-z\d])")  # XXXXX1234, X8812, 98XXXXXX12
_TOLLFREE_RE = re.compile(r"(?<!\d)(?:1800|1860)[\s-]?\d{2,4}[\s-]?\d{2,5}(?:[\s-]?\d{1,5})?(?!\d)")
_MOBILE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
_LONGNUM_RE = re.compile(r"\b\d{11,}\b")                                            # UPI / IMPS reference numbers


def _keep_letters(text: str) -> str:
    """Replace everything except letters / combining marks (any script) with a space."""
    return "".join(
        ch if (unicodedata.category(ch)[0] in "LM" or ch.isspace()) else " " for ch in text
    )


def clean_text(text: str, do_normalize: bool = True) -> str:
    text = str(text)
    text = _EMAIL_RE.sub(" emailtoken ", text)        # before normalising: '@' would be read as leetspeak 'a'
    text = _UPI_RE.sub(" upiid ", text)
    if do_normalize:
        text = normalize(text)
    text = text.lower()
    text = URL_RE.sub(lambda m: f" {classify_url(m.group(0))} ", text)
    text = _MASKED_RE.sub(" maskedtoken ", text)
    text = _TOLLFREE_RE.sub(" tollfreetoken ", text)
    text = _MOBILE_RE.sub(" mobiletoken ", text)
    text = _LONGNUM_RE.sub(" refnumtoken ", text)
    text = re.sub(r"\d+", " num ", text)
    text = _keep_letters(text)
    return re.sub(r"\s+", " ", text).strip()


def clean_text_raw(text: str) -> str:
    """Same as clean_text but WITHOUT the anti-evasion layer (used for ablations)."""
    return clean_text(text, do_normalize=False)
