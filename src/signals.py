"""Plain-language red flags and reassuring signs (the checklist shown next to the verdict).

These are transparent rules, shown to the user so the verdict is easy to understand. Most of them only explain.
A few STRONG rules (rule_risk) also feed the fused risk score as their own evidence source, because a bag-of-words
model cannot read negation: "do not share your OTP" and "please share your OTP" contain almost the same words. Patterns cover
English, Hinglish, Hindi, Tanglish and Tamil.
"""
import re

from .domains import classify_url
from .normalize import normalize
from .preprocess import URL_RE


def _rx(*words):
    return re.compile("|".join(words), re.IGNORECASE)


SECRET = r"(otp|o\.t\.p|pin|cvv|password|passcode|ओटीपी|पिन)"
ASK = _rx(rf"\b(share|send|tell|give|forward|reply with|provide|enter|bata\w*|bhej\w*|sollunga|anuppunga)\b[^.?!]{{0,40}}\b{SECRET}\b",
          rf"\b{SECRET}\b[^.?!]{{0,30}}\b(share|send|tell|bata\w*|bata do|bhejo|sollunga|batayein)\b",
          r"ओटीपी[^।]{0,20}(बताएं|बताइए|भेजें)", r"OTP\s*ஐ\s*(சொல்|அனுப்ப)")
NEVER = _rx(rf"\b(never|do not|don't|not to|na karein|mat|kabhi nahi)\b[^.?!]{{0,40}}\b({SECRET}|share)",
            r"(साझा न करें|शेयर न करें|कभी नहीं)", r"(பகிர வேண்டாம்|ஒருபோதும்)", r"never asks?")
URGENT = _rx(r"\b(immediately|urgent(ly)?|right now|within \d+ (hours?|hrs?|mins?|minutes?)|today itself|last chance|"
             r"before midnight|turant|abhi|jaldi|udane|ippove|ippo)\b", r"(तुरंत|अभी|जल्दी)", r"(உடனே|உடனடியாக|இப்போதே)")
THREAT = _rx(r"\b(block(ed)?|suspend(ed)?|deactivat\w+|disconnect\w*|blacklist\w*|terminat\w+|clos(ed|ure)|"
             r"arrest\w*|legal action|court action|penalty|band ho|kat (di )?jayegi|cut aagum|block aagum)\b",
             r"(बंद|गिरफ्तार|काट दी)", r"(முடக்க|கைது|துண்டிக்க)")
PRIZE = _rx(r"\b(congratulations|you (have )?won|winner|lottery|lucky draw|jackpot|prize|gift worth|badhai|jeete|"
            r"vazhthukkal|parisu)\b", r"(बधाई|लॉटरी|इनाम)", r"(வாழ்த்துக்கள்|பரிசு)")
EARN = _rx(r"\b(earn|daily income|per day|work from home|part[- ]time|guaranteed returns?|\d+% returns?|"
           r"double your|kamao|sambathi\w*)\b")
FEE = _rx(r"\b(registration fee|processing fee|refundable fee|advance fee|deposit rs|pay rs [\d,]+ (to|for) (get|confirm|unlock))\b")
PIN_RECEIVE = _rx(r"\b(scan|enter)\b[^.?!]{0,60}\b(upi pin|pin)\b[^.?!]{0,40}\b(receive|get|refund)\b",
                  r"\b(upi pin)\b[^.?!]{0,40}\b(receive|refund)\b")
SECRECY = _rx(r"\b(do not (tell|inform) anyone|don't tell anyone|keep (this )?(secret|confidential)|stay on (the )?(video )?call)\b")
APP = _rx(r"\b(download|install)\b[^.?!]{0,30}\b(app|apk)\b", r"\.apk\b")
NEW_NUMBER = _rx(r"\b(my new number|new number|phone (is )?broke|lost my phone)\b")
IGNORE_IF = _rx(r"\b(ignore if|please ignore|if already paid|ignore this)\b", r"(अनदेखा करें)", r"(புறக்கணிக்கவும்)")
BRANCH = _rx(r"\b(visit (your )?(nearest )?branch|official app|no link is sent|we never send|never send links?)\b")
TOLLFREE = re.compile(r"(?<!\d)(1800|1860)[\s-]?\d")
MOBILE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
MASKED = re.compile(r"(?i)(?<![a-z])(\d{0,4}[x*]{2,}\d{2,6}|[x*]+\d{3,6})(?![a-z\d])")


_USER_ACTION = re.compile(r"(?i)\b(to |and |please )?block (the |your )?(card|a/c|account)\b|\bsms block\b")


def flags(text: str):
    """Return (red, green): two lists of short plain-language reasons."""
    t = normalize(str(text))
    red, green = [], []
    never = bool(NEVER.search(t))
    if ASK.search(t) and not never:
        red.append("Asks you to share an OTP, PIN, CVV or password")
    if PIN_RECEIVE.search(t):
        red.append("Asks for your UPI PIN to 'receive' money (a PIN only ever sends money)")
    if THREAT.search(_USER_ACTION.sub(" ", t)):
        red.append("Threatens a block, cut-off, penalty or arrest")
    if URGENT.search(t):
        red.append("Pushes you to act immediately")
    if PRIZE.search(t):
        red.append("Promises a prize, lottery or gift")
    if EARN.search(t):
        red.append("Promises easy money or guaranteed returns")
    if FEE.search(t):
        red.append("Asks for a fee or deposit before you get anything")
    if SECRECY.search(t):
        red.append("Tells you to keep it secret or stay on a call")
    if APP.search(t):
        red.append("Asks you to download an app or APK file")
    if NEW_NUMBER.search(t):
        red.append("Claims to be someone you know on a new number")
    kinds = [classify_url(m.group(0)) for m in URL_RE.finditer(t)]
    if "chaturl" in kinds:
        red.append("Sends you to a WhatsApp or Telegram chat")
    if "shorturl" in kinds:
        red.append("Uses a shortened link that hides where it goes")
    if "apkurl" in kinds and "Asks you to download an app or APK file" not in red:
        red.append("Links to an app file")
    if "urltoken" in kinds:
        red.append("Contains a link to a website that is not a known official site")
    if MOBILE.search(t) and not MASKED.search(t) and re.search(r"(?i)call|contact|whatsapp|sampark|ku call|அழைக்க|संपर्क", t):
        red.append("Asks you to call or message a private mobile number")

    if never:
        green.append("Warns you never to share your OTP or PIN")
    if TOLLFREE.search(t):
        green.append("Gives a toll-free (1800 / 1860) helpline, as banks do")
    if MASKED.search(t):
        green.append("Shows a masked account or card number (XXXX1234), as banks do")
    if "officialurl" in kinds:
        green.append("Links only to a known official website")
    if IGNORE_IF.search(t):
        green.append("Says to ignore it if you have already acted")
    if BRANCH.search(t):
        green.append("Points you to a branch or official app, not a link")
    return red, green


def rule_risk(text: str):
    """(probability, reasons) from the few rules strong enough to count as evidence on their own."""
    t = normalize(str(text))
    never = bool(NEVER.search(t))
    hits = []
    if PIN_RECEIVE.search(t):
        hits.append((0.90, "Asks for a UPI PIN to receive money"))
    if ASK.search(t) and not never:
        hits.append((0.85, "Asks you to share an OTP, PIN, CVV or password"))
    if SECRECY.search(t) and THREAT.search(t):
        hits.append((0.75, "Threat plus an order to keep it secret"))
    if NEW_NUMBER.search(t) and re.search(r"(?i)\b(rs\.?|inr|send|upi|bhej|anupp)|₹", t):
        hits.append((0.70, "Someone 'on a new number' asking for money"))
    if not hits:
        return 0.0, []
    return max(h[0] for h in hits), [h[1] for h in hits]
