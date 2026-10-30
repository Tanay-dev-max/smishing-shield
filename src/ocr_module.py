"""Image input: extract text from a scam screenshot with Tesseract OCR."""
import os
import re
import shutil

from PIL import Image, ImageOps

_WIN_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _configure_tesseract():
    import pytesseract

    if shutil.which("tesseract") is None and os.path.exists(_WIN_DEFAULT):
        pytesseract.pytesseract.tesseract_cmd = _WIN_DEFAULT
    return pytesseract


def _languages(pytesseract):
    """eng + hin + tam, limited to the language packs actually installed."""
    try:
        have = set(pytesseract.get_languages(config=""))
    except Exception:
        have = {"eng"}
    langs = [l for l in ("eng", "hin", "tam") if l in have] or ["eng"]
    return "+".join(langs)


def extract_text(image: Image.Image) -> str:
    """OCR a PIL image -> text only (kept for backwards compatibility)."""
    return extract_with_confidence(image)["text"]


def extract_with_confidence(image: Image.Image) -> dict:
    """OCR a PIL image.  Returns {'text', 'confidence' (0-1), 'languages'}.

    confidence = mean Tesseract word confidence; the fusion layer uses it to decide how much to
    trust the text read from a screenshot.  Raises RuntimeError with install help if Tesseract is missing.
    """
    pytesseract = _configure_tesseract()
    img = ImageOps.exif_transpose(image).convert("L")      # greyscale
    if img.width < 1200:                                      # upscale small screenshots
        scale = 1200 / img.width
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    img = ImageOps.autocontrast(img)
    try:
        langs = _languages(pytesseract)
        data = pytesseract.image_to_data(img, lang=langs, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError(
            "Tesseract OCR is not installed. Install it from "
            "https://github.com/UB-Mannheim/tesseract/wiki (Windows) and restart."
        ) from e
    words, confs = [], []
    for w, c in zip(data["text"], data["conf"]):
        if w.strip():
            words.append(w.strip())
            try:
                c = float(c)
            except ValueError:
                c = -1.0
            if c >= 0:
                confs.append(c)
    text = " ".join(words)
    # OCR often inserts a space inside links ("bit. ly/abc") - repair so URL checks still work
    text = re.sub(r"(?<=\w)\.\s+(?=[\w-]+/)", ".", text)
    conf = float(sum(confs) / len(confs) / 100.0) if confs else 0.0
    return {"text": text, "confidence": conf, "languages": langs}
