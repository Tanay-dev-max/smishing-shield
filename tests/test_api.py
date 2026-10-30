"""API tests (need `python train_models.py` first).  Run:  python -m pytest -q tests/test_api.py"""
import io

import pytest
from fastapi.testclient import TestClient

from api import app
from src.predictor import available_models
from src.synth_images import make_qr, render_chat

pytestmark = pytest.mark.skipif(not available_models(), reason="train a model first")
client = TestClient(app)


def _png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_health_and_models():
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/models").json()["models"]


def test_text_scam_and_safe():
    r = client.post("/analyze/text", json={"text": "Dear customer your SBI account will be blocked. Update KYC: http://sbi-kyc.xyz/verify"}).json()
    assert r["verdict"] == "SCAM" and 0 <= r["risk_score"] <= 1
    s = client.post("/analyze/text", json={"text": "482913 is your OTP for login. Do not share it. Valid 10 minutes."}).json()
    assert s["verdict"] == "SAFE"


def test_text_hindi_and_language_field():
    r = client.post("/analyze/text", json={"text": "आपका खाता आज रात बंद हो जाएगा, तुरंत केवाईसी अपडेट करें"}).json()
    assert r["language"] == "hi"


def test_validation_error():
    assert client.post("/analyze/text", json={"text": ""}).status_code == 422


def test_explain_endpoint():
    r = client.post("/explain", json={"text": "You won a lottery prize claim now", "method": "lime"}).json()
    assert r["words"] and "word" in r["words"][0]


def test_image_endpoint_ocr_and_qr():
    pytest.importorskip("pytesseract")
    img = render_chat("URGENT: Your parcel is held at customs. Pay the fee now to release it.", qr=make_qr("upi://pay?pa=x@okbank&am=99"))
    r = client.post("/analyze/image", files={"file": ("s.png", _png(img), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["qr"]["found"] and body["verdict"] in ("SCAM", "SUSPICIOUS") and body["ocr"]["text"]


def test_multimodal_endpoint_text_plus_image():
    img = render_chat("Scan to receive your refund", qr=make_qr("upi://pay?pa=x@okbank&am=499"))
    r = client.post("/analyze/multimodal", data={"text": "refund pending"},
                    files={"image": ("s.png", _png(img), "image/png")})
    assert r.status_code == 200 and r.json()["verdict"] in ("SCAM", "SUSPICIOUS")


def test_bad_image_rejected():
    r = client.post("/analyze/image", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_multimodal_requires_input():
    assert client.post("/analyze/multimodal").status_code == 400


def test_web_ui_and_results_served():
    r = client.get("/")
    assert r.status_code == 200 and "SMiShing Shield" in r.text and "text/html" in r.headers["content-type"]
    assert client.get("/results/xai_summary.json").status_code == 200


def test_feedback_is_stored(tmp_path, monkeypatch):
    import src.retrain as rt
    monkeypatch.setattr(rt, "FEEDBACK", tmp_path / "feedback.csv")
    r = client.post("/feedback", json={"text": "Your OTP is 1234, do not share it.", "label": "safe", "verdict_shown": "SCAM"})
    assert r.status_code == 200 and r.json()["feedback_total"] == 1
    assert client.get("/feedback/stats").json()["feedback_total"] == 1


def test_analysis_returns_flags():
    j = client.post("/analyze/text", json={"text": "Please share the OTP you received to stop your card block."}).json()
    assert j["red_flags"] and j["verdict"] in ("SCAM", "SUSPICIOUS")
