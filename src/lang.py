"""Tiny dependency-free language / script identifier for Indian SMS traffic.

Script detection is exact for Devanagari (Hindi) and Tamil. For Latin script we separate
English from romanised Hindi ("Hinglish") and romanised Tamil ("Tanglish") using small
function-word lexicons - good enough for routing and for per-language reporting.
"""
import re

_DEV = re.compile(r"[ऀ-ॿ]")
_TAM = re.compile(r"[஀-௿]")

HINGLISH = {
    "aap", "aapka", "aapki", "aapke", "apna", "apni", "apka", "hai", "hain", "hua", "hui", "hoga", "hogi",
    "kripya", "turant", "abhi", "karo", "kare", "karen", "kar", "karna", "nahi", "nahin", "mat", "ko", "ka",
    "ki", "ke", "se", "par", "pe", "mein", "me", "liye", "wala", "wali", "jaldi", "band", "ho", "jayega",
    "jayegi", "jaega", "bhejo", "bhej", "bheje", "milega", "mila", "jeeta", "jeete", "inaam", "paisa", "paise",
    "khata", "bhai", "yaar", "kal", "aaj", "ghar", "theek", "kya", "kyun", "bata", "batao", "dhanyavad",
    "shukriya", "rupaye", "rupay", "jama", "nikal", "sampark", "link", "par", "click", "warna", "varna",
}
TANGLISH = {
    "ungal", "ungalukku", "unga", "ungaloda", "illa", "illai", "venum", "vendam", "seiyunga", "pannunga",
    "panunga", "kudunga", "anuppunga", "udane", "ippove", "ippo", "nalla", "romba", "enna", "epdi", "eppadi",
    "irukku", "irukkum", "aagum", "aagidum", "kidaikum", "kidaithathu", "vazhthukkal", "nandri", "thodarbu",
    "kollavum", "kaasu", "panam", "vanga", "poga", "sollunga", "sollu", "amma", "appa", "thambi", "anna",
    "veetuku", "vandhuten", "varen", "iruken", "mudiyum", "mudiyathu", "nu", "la", "ku", "oda",
}
_WORDS = re.compile(r"[a-z]+")


def detect_language(text: str) -> str:
    """Return one of: 'hi', 'ta', 'hinglish', 'tanglish', 'en'."""
    s = str(text)
    dev, tam = len(_DEV.findall(s)), len(_TAM.findall(s))
    if dev or tam:
        return "hi" if dev >= tam else "ta"
    words = _WORDS.findall(s.lower())
    if not words:
        return "en"
    h = sum(w in HINGLISH for w in words)
    t = sum(w in TANGLISH for w in words)
    if max(h, t) >= 2 or (max(h, t) >= 1 and max(h, t) / len(words) >= 0.2):
        return "hinglish" if h >= t else "tanglish"
    return "en"


LANG_NAMES = {"en": "English", "hi": "Hindi (Devanagari)", "ta": "Tamil (script)",
              "hinglish": "Hinglish (romanised Hindi)", "tanglish": "Tanglish (romanised Tamil)"}
