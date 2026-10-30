"""Unit tests for the deterministic parts.  Run:  python -m pytest -q"""
import io

import pytest
from PIL import Image

from src.fusion import fuse, reliability, verdict_from_risk
from src.lang import detect_language
from src.normalize import normalize
from src.preprocess import clean_text
from src.qr_module import analyze_qr
from src.synth_images import make_qr, render_chat
from src.url_analyzer import analyze_urls, extract_urls


# ------------------------------------------------------------------ normaliser
@pytest.mark.parametrize("attack,expected", [
    ("Your account is bl0cked", "blocked"),
    ("account is b l o c k e d now", "blocked"),
    ("Win​ner Cl​aim", "Winner Claim"),
    ("Yоur accоunt", "Your account"),
    ("Update K Y C now", "KYC"),
    ("hxxp://evil[.]xyz/verify", "http://evil.xyz/verify"),
])
def test_normalize_undoes_evasion(attack, expected):
    assert expected in normalize(attack)


def test_normalize_leaves_real_numbers_alone():
    assert "482913" in normalize("OTP 482913 valid 10 min")


# ------------------------------------------------------------------ preprocessing / language
def test_clean_masks_links_and_numbers():
    out = clean_text("Call 9876543210 or open http://bit.ly/abc, balance Rs 1,250")
    assert "shorturl" in out and "mobiletoken" in out and "num" in out
    assert "9876543210" not in out


def test_clean_types_numbers_and_links():
    out = clean_text("Rs 5,000 debited from A/c XXXXX1234. Ref 630512345678. Not you? Call 1800-123-4567. "
                     "Pay to help.pay@ybl. Join wa.me/919900887766. See https://www.incometax.gov.in or http://sbi-kyc.xyz")
    for tok in ["maskedtoken", "refnumtoken", "tollfreetoken", "upiid", "chaturl", "officialurl", "urltoken"]:
        assert tok in out, tok
    assert "mobiletoken" not in out           # a 12-digit reference number is not a phone number


def test_clean_keeps_devanagari_and_tamil_marks():
    assert clean_text("आपका खाता बंद") == "आपका खाता बंद"
    assert clean_text("உங்கள் வங்கி கணக்கு") == "உங்கள் வங்கி கணக்கு"


@pytest.mark.parametrize("text,lang", [
    ("Your account will be blocked", "en"),
    ("आपका खाता आज रात बंद हो जाएगा", "hi"),
    ("உங்கள் வங்கி கணக்கு முடக்கப்படும்", "ta"),
    ("aapka account band ho jayega turant kyc karo", "hinglish"),
    ("ungal account block aagidum udane update pannunga", "tanglish"),
])
def test_language_detection(text, lang):
    assert detect_language(text) == lang


# ------------------------------------------------------------------ URL analysis
def test_url_levels():
    assert analyze_urls("see https://www.amazon.in/orders")["level"] in ("None", "Low")
    assert analyze_urls("pay at http://sbi-kyc-update.xyz/verify")["level"] == "High"
    assert analyze_urls("no link here")["level"] == "None"


def test_brand_impersonation_flagged():
    rep = analyze_urls("http://hdfc-secure.top/login")
    assert any("imitates 'hdfc'" in r for r in rep["reasons"])
    assert not any("imitates" in r for r in analyze_urls("https://www.hdfcbank.com/")["reasons"])


def test_extract_urls():
    assert extract_urls("go to bit.ly/abc12 now") == ["bit.ly/abc12"]


# ------------------------------------------------------------------ fusion
def test_fusion_noisy_or_monotone():
    base = fuse([("t", 0.2, 1.0)])["risk"]
    assert fuse([("t", 0.2, 1.0)], p_url=0.85)["risk"] > base
    assert fuse([("t", 0.2, 1.0)], p_url=0.45, p_qr=0.8)["risk"] > fuse([("t", 0.2, 1.0)], p_url=0.45)["risk"]


def test_fusion_strong_link_overrides_harmless_text():
    assert fuse([("t", 0.05, 1.0)], p_url=0.85)["verdict"] == "SCAM"


def test_low_confidence_shrinks_to_prior_not_to_safe():
    r = fuse([("ocr", 0.95, reliability(0.30, "image"))])
    assert 0.25 <= r["risk"] < 0.95 and r["warnings"]


def test_verdict_thresholds():
    assert [verdict_from_risk(x) for x in (0.1, 0.3, 0.5)] == ["SAFE", "SUSPICIOUS", "SCAM"]


# ------------------------------------------------------------------ QR
def test_qr_phishing_link_detected():
    img = render_chat("Scan to continue", qr=make_qr("http://sbi-kyc.xyz/login"))
    res = analyze_qr(img)
    assert res["found"] and res["risk"] >= 0.8


def test_qr_upi_collect_with_amount_is_high_risk():
    img = render_chat("Scan to receive refund", qr=make_qr("upi://pay?pa=refund1@okbank&pn=Refund&am=4999&cu=INR"))
    res = analyze_qr(img)
    assert res["found"] and res["risk"] >= 0.8 and any("never scan to receive" in f for f in res["findings"])


def test_image_without_qr():
    assert analyze_qr(render_chat("hello"))["found"] is False


# ------------------------------------------------------------------ red-flag rules
from src.signals import flags, rule_risk  # noqa: E402


def test_rule_catches_otp_request_but_not_warning():
    assert rule_risk("Sir, I am calling from the bank. Please share the OTP you just received.")[0] >= 0.8
    assert rule_risk("Your OTP is 4412. Do not share it with anyone. The bank never asks for OTP.")[0] == 0.0


def test_rule_catches_pin_to_receive():
    assert rule_risk("Scan this QR code and enter your UPI PIN to receive Rs 15,000.")[0] >= 0.9


def test_flags_recognise_bank_alert_signs():
    red, green = flags("Rs 5,000 debited from A/c XXXXX1234. If not done by you, block your card by calling 1800-123-4567.")
    assert any("toll-free" in g for g in green) and any("masked" in g for g in green)
    assert not any("Threatens" in r for r in red)        # 'block your card' is advice, not a threat


def test_flags_recognise_scam_signs():
    red, _ = flags("Congratulations! You won Rs 25 lakh. Contact 9876543210 on WhatsApp immediately.")
    assert any("prize" in r for r in red) and any("mobile" in r for r in red) and any("immediately" in r for r in red)
