"""Voice input: speech-to-text with faster-whisper.

Default = TRANSCRIBE in the spoken language (Hindi / Tamil / English ...), because the classifier is
multilingual and reads Hindi / Tamil text directly. translate_to_english=True is available as a fallback
for English-only models.  Whisper size via env WHISPER_SIZE (tiny | base | small; default "base").
Install:  pip install faster-whisper   (model downloads on first use)
NOTE: this module needs a model download, so it is NOT exercised by the offline test-suite.
"""
import math
import os
import tempfile

_models = {}


def _get_model():
    size = os.environ.get("WHISPER_SIZE", "base")
    if size not in _models:
        from faster_whisper import WhisperModel

        _models[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _models[size]


def transcribe_detailed(audio_bytes: bytes, suffix: str = ".wav", translate_to_english: bool = False) -> dict:
    """Return {'text', 'language', 'language_probability', 'confidence' (0-1)}."""
    try:
        model = _get_model()
    except ImportError as e:
        raise RuntimeError("Voice support needs faster-whisper: run  pip install faster-whisper") from e

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(audio_bytes)
        path = f.name
    try:
        segments, info = model.transcribe(path, task="translate" if translate_to_english else "transcribe",
                                          vad_filter=True)
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs).strip()
        conf = (sum(math.exp(s.avg_logprob) for s in segs) / len(segs)) if segs else 0.0
        return {"text": text, "language": info.language,
                "language_probability": float(info.language_probability), "confidence": float(conf)}
    finally:
        os.remove(path)


def transcribe(audio_bytes: bytes, suffix: str = ".wav", translate_to_english: bool = False):
    """Backwards-compatible: return (text, detected_language)."""
    r = transcribe_detailed(audio_bytes, suffix, translate_to_english)
    return r["text"], r["language"]
