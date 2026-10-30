"""SMiShing Shield REST API  (FastAPI).

Run:   uvicorn api:app --host 0.0.0.0 --port 8000
Web UI: http://localhost:8000/        (web/index.html, served by this same app)
Docs: http://localhost:8000/docs   (interactive Swagger UI, generated automatically)

Endpoints
  GET  /health                 liveness + which model is loaded
  GET  /models                 models found on disk
  POST /analyze/text           {"text": "...", "explain": false}
  POST /analyze/image          multipart file=<screenshot>        -> OCR + QR + fusion
  POST /analyze/audio          multipart file=<voice note>        -> speech-to-text + fusion
  POST /analyze/multimodal     any combination of text / image / audio fields -> ONE fused risk score
  POST /explain                {"text": "...", "method": "lime|shap"}
Env:  SMISHING_MODEL = display name of the model to serve (default: first available)
"""
import io
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from src.explainers import lime_explain, shap_explain
from src.predictor import analyze_sources, available_models

app = FastAPI(title="SMiShing Shield API", version="2.0",
              description="Multilingual (EN/HI/TA/Hinglish/Tanglish), multimodal (text + screenshot + QR + voice) "
                          "scam-message detection with Explainable AI.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_state = {"name": None, "model": None}


def get_model():
    if _state["model"] is None:
        models = available_models()
        if not models:
            raise HTTPException(503, "No trained model found. Run `python train_models.py` first.")
        name = os.environ.get("SMISHING_MODEL")
        name = name if name in models else next(iter(models))
        _state["name"], _state["model"] = name, models[name]()
    return _state["model"]


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, examples=["Your SBI account will be blocked. Update KYC: http://sbi-kyc.xyz"])
    explain: bool = False


class ExplainIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    method: str = Field("lime", pattern="^(lime|shap)$")


def _clean(result: dict, model_name: str) -> dict:
    """Make the result JSON-friendly and add the model name."""
    return {
        "verdict": result["verdict"], "risk_score": round(result["risk"], 4),
        "text_model_probability": round(result["scam_probability"], 4),
        "language": result["language"], "language_name": result["language_name"],
        "evidence": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in result["evidence"]],
        "link_analysis": result["url_report"], "qr": result["qr"], "warnings": result["warnings"],
        "red_flags": result.get("red_flags", []), "green_flags": result.get("green_flags", []),
        "model": model_name,
    }


def _top_words(pairs, k=8):
    return [{"word": w, "weight": round(v, 4)} for w, v in sorted(pairs, key=lambda p: -abs(p[1]))[:k]]


_HERE = os.path.dirname(os.path.abspath(__file__))


@app.get("/", include_in_schema=False)
def home():
    """The web UI (web/index.html)."""
    return FileResponse(os.path.join(_HERE, "web", "index.html"))


if os.path.isdir(os.path.join(_HERE, "results")):  # charts + CSVs shown on the 'How well it works' page
    app.mount("/results", StaticFiles(directory=os.path.join(_HERE, "results")), name="results")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _state["name"], "models_available": list(available_models())}


@app.get("/models")
def models():
    return {"models": list(available_models()), "serving": _state["name"]}


@app.post("/analyze/text")
def analyze_text(body: TextIn):
    pipe = get_model()
    res = analyze_sources(pipe, [(body.text, "typed text", None, "text")])
    out = _clean(res, _state["name"])
    if body.explain:
        out["explanation_lime"] = _top_words(lime_explain(pipe, body.text))
    return out


def _read_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "Could not read the uploaded file as an image.")


def _ocr_and_qr(img: Image.Image):
    from src.ocr_module import extract_with_confidence
    from src.qr_module import analyze_qr

    try:
        ocr = extract_with_confidence(img)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    return ocr, analyze_qr(img)


@app.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    pipe = get_model()
    ocr, qr = _ocr_and_qr(_read_image(await file.read()))
    res = analyze_sources(pipe, [(ocr["text"], "screenshot (OCR)", ocr["confidence"], "image")], qr=qr)
    out = _clean(res, _state["name"])
    out["ocr"] = {"text": ocr["text"], "confidence": round(ocr["confidence"], 3), "languages": ocr["languages"]}
    return out


@app.post("/analyze/audio")
async def analyze_audio(file: UploadFile = File(...)):
    pipe = get_model()
    from src.voice_module import transcribe_detailed

    suffix = "." + (file.filename or "audio.wav").rsplit(".", 1)[-1]
    try:
        tr = transcribe_detailed(await file.read(), suffix=suffix)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    res = analyze_sources(pipe, [(tr["text"], "voice note (transcript)", tr["confidence"], "audio")])
    out = _clean(res, _state["name"])
    out["transcript"] = tr
    return out


@app.post("/analyze/multimodal")
async def analyze_multimodal(text: str = Form(None), image: UploadFile = File(None), audio: UploadFile = File(None)):
    """Any combination of the three inputs -> one fused risk score."""
    if not (text or image or audio):
        raise HTTPException(400, "Send at least one of: text, image, audio.")
    pipe = get_model()
    sources, qr, extra = [], None, {}
    if text and text.strip():
        sources.append((text, "typed text", None, "text"))
    if image is not None:
        ocr, qr = _ocr_and_qr(_read_image(await image.read()))
        sources.append((ocr["text"], "screenshot (OCR)", ocr["confidence"], "image"))
        extra["ocr"] = {"text": ocr["text"], "confidence": round(ocr["confidence"], 3)}
    if audio is not None:
        from src.voice_module import transcribe_detailed

        try:
            tr = transcribe_detailed(await audio.read(), suffix="." + (audio.filename or "a.wav").rsplit(".", 1)[-1])
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        sources.append((tr["text"], "voice note (transcript)", tr["confidence"], "audio"))
        extra["transcript"] = tr
    out = _clean(analyze_sources(pipe, sources, qr=qr), _state["name"])
    out.update(extra)
    return out


class FeedbackIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    label: str = Field(..., pattern="^(scam|safe)$")
    verdict_shown: str = ""


@app.post("/feedback")
def feedback(body: FeedbackIn):
    """Store a correction from the user. It is used the next time /retrain runs."""
    from src.retrain import add_feedback
    return {"stored": True, "feedback_total": add_feedback(body.text, body.label, body.verdict_shown)}


@app.get("/feedback/stats")
def feedback_stats():
    import pandas as pd

    from src.retrain import feedback_count
    log = os.path.join(_HERE, "results", "retrain_log.csv")
    last = pd.read_csv(log).iloc[-1].to_dict() if os.path.exists(log) else None
    return {"feedback_total": feedback_count(), "last_retrain": last}


@app.post("/retrain")
def retrain_now():
    """Refit the deployed model with feedback; swap it in only if it passes the challenge-set quality gate."""
    from src.retrain import retrain
    result = retrain()
    if result["accepted"]:
        _state["model"] = None                     # reload on the next request
    return result


@app.post("/explain")
def explain(body: ExplainIn):
    pipe = get_model()
    pairs = lime_explain(pipe, body.text) if body.method == "lime" else shap_explain(pipe, body.text)
    return {"method": body.method, "model": _state["name"], "words": _top_words(pairs, 12)}
