"""Link categories used by the text preprocessor (and the red-flag checklist).

The text model never sees raw URLs. Instead each link becomes one token that says what KIND of link it is:
  officialurl  - a known official domain (banks, government .gov.in / .nic.in, big Indian services)
  shorturl     - a URL shortener that hides the destination
  chaturl      - an invite to a chat app (wa.me, t.me, chat.whatsapp.com) - common in job / investment scams
  apkurl       - a link to an Android app file
  urltoken     - any other link
"""
import re
from urllib.parse import urlparse

_TWO_PART_SUFFIX = {"co.in", "gov.in", "org.in", "net.in", "ac.in", "nic.in", "edu.in", "res.in", "com.au", "co.uk"}

TRUSTED = {
    # banks, cards, payments
    "sbi.co.in", "onlinesbi.sbi", "onlinesbi.com", "sbicard.com", "hdfcbank.com", "hdfc.com", "icicibank.com",
    "axisbank.com", "kotak.com", "pnbindia.in", "bankofbaroda.in", "canarabank.com", "indianbank.in",
    "unionbankofindia.co.in", "idfcfirstbank.com", "yesbank.in", "paytm.com", "phonepe.com", "pay.google.com",
    "npci.org.in", "rbi.org.in",
    # investments, insurance, pensions
    "camsonline.com", "kfintech.com", "licindia.in", "nsdl.co.in", "cdslindia.com", "amfiindia.com",
    "hdfcfund.com", "sbimf.com", "amc.ppfas.com",
    # telecom, utilities, travel, shopping
    "jio.com", "myjio.com", "airtel.in", "airtel.com", "myvi.in", "irctc.co.in", "goindigo.in", "airindia.com",
    "amazon.in", "amazon.com", "amzn.in", "flipkart.com", "myntra.com", "swiggy.com", "zomato.com",
    "bescom.co.in", "tnebltd.gov.in",
}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "shorturl.at", "ow.ly", "tiny.cc"}
CHAT = {"wa.me", "t.me", "chat.whatsapp.com", "telegram.me"}


def registered_domain(host: str) -> str:
    parts = host.lower().strip(".").split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in _TWO_PART_SUFFIX:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def host_of(url: str) -> str:
    full = url if re.match(r"^https?://", url, re.I) else "http://" + url
    return (urlparse(full).hostname or "").lower()


def is_official(host: str) -> bool:
    return (registered_domain(host) in TRUSTED or host in TRUSTED
            or host.endswith((".gov.in", ".nic.in")) or host in {"gov.in", "nic.in"})


def classify_url(url: str) -> str:
    host = host_of(url)
    if host in CHAT or registered_domain(host) in CHAT:
        return "chaturl"
    if host in SHORTENERS:
        return "shorturl"
    if ".apk" in url.lower():
        return "apkurl"
    if is_official(host):
        return "officialurl"
    return "urltoken"
