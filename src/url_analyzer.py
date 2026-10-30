"""Rule-based URL risk scoring for links found inside a message."""
import re
from urllib.parse import urlparse

from .preprocess import URL_RE

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy",
    "shorturl.at", "ow.ly", "tiny.cc", "wa.me",
}
RISKY_TLDS = {
    "xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "icu", "buzz",
    "club", "site", "online", "live", "shop", "store",
}
RISKY_WORDS = [
    "kyc", "verify", "update", "login", "secure", "bank", "refund", "claim",
    "reward", "prize", "upi", "pan", "aadhaar", "otp", "suspend", "blocked",
    "free", "gift", "lottery", "customs", "airdrop",
]


# official domains of brands scammers love to impersonate (India-focused)
OFFICIAL = {
    "sbi": {"sbi.co.in", "onlinesbi.sbi", "onlinesbi.com", "sbicard.com"},
    "hdfc": {"hdfcbank.com", "hdfc.com", "hdfcfund.com", "hdfclife.com"},
    "icici": {"icicibank.com", "icicidirect.com", "iciciprulife.com"},
    "axis": {"axisbank.com"}, "kotak": {"kotak.com"}, "pnb": {"pnbindia.in"},
    "paytm": {"paytm.com"}, "phonepe": {"phonepe.com"}, "gpay": {"pay.google.com"},
    "amazon": {"amazon.in", "amazon.com", "amzn.in", "amzn.to"}, "flipkart": {"flipkart.com"},
    "indiapost": {"indiapost.gov.in"}, "incometax": {"incometax.gov.in", "incometaxindia.gov.in"},
    "aadhaar": {"uidai.gov.in"}, "uidai": {"uidai.gov.in"}, "npci": {"npci.org.in"},
    "jio": {"jio.com", "myjio.com"}, "airtel": {"airtel.in", "airtel.com"}, "irctc": {"irctc.co.in"},
}
_TWO_PART_SUFFIX = {"co.in", "gov.in", "org.in", "net.in", "ac.in", "nic.in", "com.au", "co.uk"}


def registered_domain(host: str) -> str:
    parts = host.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in _TWO_PART_SUFFIX:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def extract_urls(text: str):
    return [m.group(0).rstrip(".,);]") for m in URL_RE.finditer(text)]


def _score_url(url: str):
    reasons, score = [], 0
    full = url if re.match(r"^https?://", url, re.I) else "http://" + url
    parsed = urlparse(full)
    host = (parsed.hostname or "").lower()
    tld = host.rsplit(".", 1)[-1] if "." in host else ""

    if host in SHORTENERS:
        score += 2
        reasons.append("URL shortener hides the real destination")
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        score += 3
        reasons.append("Uses a raw IP address instead of a domain")
    if tld in RISKY_TLDS:
        score += 2
        reasons.append(f"Suspicious top-level domain (.{tld})")
    if "@" in url:
        score += 2
        reasons.append("Contains '@' (can disguise the real host)")
    if host.startswith("xn--") or ".xn--" in host:
        score += 2
        reasons.append("Punycode domain (possible look-alike characters)")
    if host.count("-") >= 2:
        score += 1
        reasons.append("Many hyphens in the domain")
    if host.count(".") >= 3:
        score += 1
        reasons.append("Many sub-domains")
    if len(url) > 75:
        score += 1
        reasons.append("Unusually long URL")
    if not url.lower().startswith("https://"):
        score += 1
        reasons.append("Not served over HTTPS")
    reg = registered_domain(host)
    for brand, official in OFFICIAL.items():
        if brand in host and reg not in official:
            score += 3
            reasons.append(f"Looks like it imitates '{brand}' but the real domain is {reg}")
            break
    hits = [w for w in RISKY_WORDS if w in url.lower()]
    if hits:
        score += min(2, len(hits))
        reasons.append("Scam-style keywords in URL: " + ", ".join(hits[:4]))
    return score, reasons


def analyze_urls(text: str) -> dict:
    """Return {'urls': [...], 'score': int, 'level': 'None|Low|Medium|High', 'reasons': [...]}."""
    urls = extract_urls(text)
    if not urls:
        return {"urls": [], "score": 0, "level": "None", "reasons": []}
    worst, all_reasons = 0, []
    for u in urls:
        s, r = _score_url(u)
        worst = max(worst, s)
        all_reasons += [f"{u}: {x}" for x in r]
    level = "High" if worst >= 5 else "Medium" if worst >= 3 else "Low"
    return {"urls": urls, "score": worst, "level": level, "reasons": all_reasons}


def risk_probability(report: dict) -> float:
    """Map the integer URL score to a 0-1 'how scam-like is this link' value used by fusion."""
    if not report["urls"]:
        return 0.0
    from .domains import host_of, is_official
    if all(is_official(host_of(u)) for u in report["urls"]):
        return 0.02                     # every link is a known official domain
    return {"Low": 0.10, "Medium": 0.45, "High": 0.85}[report["level"]]
