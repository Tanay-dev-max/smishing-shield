"""QR-code ("quishing") analysis.

Scam screenshots often carry a QR code instead of a link, so URL filters never see it.
We decode every QR in the image with OpenCV and then:
  * http(s) payload  -> run the normal URL risk analysis
  * upi://pay?...    -> parse payee / amount.  A QR that asks you to PAY an amount while the message
                        says you will RECEIVE money is a classic Indian UPI scam: receiving money never
                        needs a PIN or a QR scan.
"""
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from .url_analyzer import analyze_urls, risk_probability


def decode_qr(image: Image.Image):
    """Return a list of decoded QR payload strings (empty if none found)."""
    import cv2

    arr = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    det = cv2.QRCodeDetector()
    payloads = []
    try:
        ok, decoded, _, _ = det.detectAndDecodeMulti(bgr)
        if ok:
            payloads = [d for d in decoded if d]
    except Exception:
        pass
    if not payloads:                                  # fall back to single-QR decoder (+ upscale)
        for scale in (1.0, 2.0):
            img = bgr if scale == 1.0 else cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            data, _, _ = det.detectAndDecode(img)
            if data:
                payloads = [data]
                break
    return payloads


def analyze_qr(image: Image.Image) -> dict:
    """{'found': bool, 'payloads': [...], 'risk': 0-1, 'findings': [str]}"""
    payloads = decode_qr(image)
    findings, risk = [], 0.0
    for p in payloads:
        low = p.lower()
        if low.startswith("upi://"):
            q = {k: v[0] for k, v in parse_qs(urlparse(p).query).items()}
            payee, name, amt = q.get("pa", "?"), q.get("pn", ""), q.get("am")
            msg = f"UPI payment QR -> payee {payee}" + (f" ({name})" if name else "")
            if amt:
                msg += f", amount Rs {amt}"
                risk = max(risk, 0.80)
                findings.append(msg + ". Scanning a QR sends money OUT - you never scan to receive money.")
            else:
                risk = max(risk, 0.45)
                findings.append(msg + ". Check the payee before paying.")
        elif low.startswith(("http://", "https://", "www.")) or "." in low.split("/")[0]:
            rep = analyze_urls(p)
            r = risk_probability(rep)
            risk = max(risk, max(r, 0.35))        # a hidden link in a QR is itself a mild red flag
            findings.append(f"QR links to {p} (link risk: {rep['level']})")
            findings += [x for x in rep["reasons"]]
        else:
            findings.append(f"QR contains text: {p[:80]}")
    return {"found": bool(payloads), "payloads": payloads, "risk": risk, "findings": findings}
