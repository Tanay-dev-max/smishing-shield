"""Render messages as chat-style screenshots (and QR codes) - used by multimodal_eval.py and the demo samples.

Fonts: DejaVu Sans for Latin text, FreeSerif for Devanagari / Tamil (both ship with most Linux images).
On Windows the fallbacks are Segoe UI / Nirmala UI.
"""
import io
import random
import textwrap

from PIL import Image, ImageDraw, ImageFilter, ImageFont

_LATIN = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"]
_INDIC = ["/usr/share/fonts/truetype/freefont/FreeSerif.ttf", "C:/Windows/Fonts/Nirmala.ttf", "FreeSerif.ttf"]


def _font(paths, size):
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_chat(text: str, qr: Image.Image | None = None, width: int = 720, size: int = 26, indic: bool = False) -> Image.Image:
    """Draw `text` in a grey message bubble on a chat-style background (optionally with a QR under it)."""
    font = _font(_INDIC if indic else _LATIN, size)
    chars_per_line = max(18, int((width - 120) / (size * 0.56)))
    lines = []
    for para in text.split("\n"):
        lines += textwrap.wrap(para, chars_per_line) or [""]
    line_h = int(size * 1.45)
    h_text = line_h * len(lines) + 40
    h = 90 + h_text + (qr.height + 40 if qr else 0) + 40
    img = Image.new("RGB", (width, h), (236, 229, 221))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 64], fill=(7, 94, 84))
    d.text((24, 16), "Unknown sender", font=_font(_LATIN, 26), fill="white")
    d.rounded_rectangle([24, 90, width - 60, 90 + h_text + (qr.height + 30 if qr else 0)], 18, fill="white")
    y = 108
    for ln in lines:
        d.text((44, y), ln, font=font, fill=(25, 25, 25))
        y += line_h
    if qr:
        img.paste(qr, (44, y + 8))
    return img


def make_qr(payload: str, box: int = 6) -> Image.Image:
    import qrcode

    q = qrcode.QRCode(border=3, box_size=box)
    q.add_data(payload)
    q.make(fit=True)
    return q.make_image(fill_color="black", back_color="white").convert("RGB")


# ---------------------------------------------------------------- degradations (what real screenshots go through)
def degrade(img: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    if kind == "clean":
        return img
    if kind == "jpeg_q30":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=30)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(1.3))
    if kind == "low_res":                                   # forwarded / re-shared screenshot
        return img.resize((img.width // 2, img.height // 2), Image.BILINEAR)
    if kind == "jpeg_q8":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=8)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if kind == "blur_heavy":
        return img.filter(ImageFilter.GaussianBlur(2.6))
    if kind == "low_res_x4":
        return img.resize((max(1, img.width // 4), max(1, img.height // 4)), Image.BILINEAR)
    if kind == "rotated":                                   # photo of a screen, slightly skewed
        return img.rotate(4, expand=True, fillcolor=(236, 229, 221), resample=Image.BICUBIC)
    if kind == "noisy_heavy":
        import numpy as np

        a = np.asarray(img).astype("float32")
        a = (a - 128) * 0.55 + 128 + np.random.default_rng(rng.randint(0, 10_000)).normal(0, 38, a.shape)
        return Image.fromarray(a.clip(0, 255).astype("uint8"))
    if kind == "noisy_dim":
        import numpy as np

        a = np.asarray(img).astype("float32")
        a = a * 0.75 + 20 + np.random.default_rng(rng.randint(0, 10_000)).normal(0, 14, a.shape)
        return Image.fromarray(a.clip(0, 255).astype("uint8"))
    raise ValueError(kind)


CONDITIONS = ["clean", "jpeg_q30", "blur", "low_res", "noisy_dim",
              "jpeg_q8", "blur_heavy", "low_res_x4", "rotated", "noisy_heavy"]
