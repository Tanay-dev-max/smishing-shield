"""Anti-evasion text normalisation (the adversarial *defence* layer).

Scammers dodge keyword filters with look-alike characters, spaced-out letters,
zero-width characters and leetspeak ("bl0cked", "K Y C", "ΒLOCKED" with a Greek B).
normalize() undoes those tricks BEFORE the NLP pipeline sees the text.
Evaluated in research_experiments.py (attack success with / without this layer).
"""
import re
import unicodedata

# zero-width / invisible characters used to break up words
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

# common look-alikes (Cyrillic / Greek letters that render like Latin ones)
_HOMOGLYPH = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i",
    "ѕ": "s", "ј": "j", "ԁ": "d", "һ": "h", "ո": "n",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
    "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X", "ο": "o", "ν": "v",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "У": "Y",
})

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})

# a word that contains BOTH letters and leet characters is probably an obfuscated word
_LEET_WORD = re.compile(r"\b(?=[^\s]*[A-Za-z])(?=[^\s]*[01345 7@$])[A-Za-z01345 7@$!]{3,}\b".replace(" ", ""))
# "b l o c k e d" -> "blocked"   (4+ single letters separated by single spaces/dots/dashes)
_SPACED = re.compile(r"\b(?:[A-Za-z][ .\-_*]){3,}[A-Za-z]\b")


# "K Y C" / "O T P" (3 capital letters) - the two most abused scam acronyms
_SPACED_CAPS = re.compile(r"\b(?:K[ .]Y[ .]C|O[ .]T[ .]P|U[ .]P[ .]I|P[ .]A[ .]N)\b")


def _despace(m):
    return re.sub(r"[ .\-_*]", "", m.group(0))


def _deleet(m):
    w = m.group(0)
    # leave genuine numbers, ids and hex-like tokens alone; only fix words with >=60% letters
    letters = sum(c.isalpha() for c in w)
    if letters / len(w) < 0.6:
        return w
    return w.translate(_LEET)


# "defanged" links: hxxp://evil[.]xyz  ->  http://evil.xyz
_DEFANG = [(re.compile(r"hxxp", re.I), "http"), (re.compile(r"\[\s*\.\s*\]|\(\s*\.\s*\)|\{\s*\.\s*\}"), "."),
           (re.compile(r"\[\s*:\s*\]"), ":"), (re.compile(r"\s+dot\s+", re.I), ".")]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))          # full-width -> ASCII, ligatures, etc.
    for rx, rep in _DEFANG:
        text = rx.sub(rep, text)
    text = text.translate(_INVISIBLE)
    text = text.translate(_HOMOGLYPH)
    text = _SPACED.sub(_despace, text)
    text = _SPACED_CAPS.sub(_despace, text)
    text = _LEET_WORD.sub(_deleet, text)
    return text
