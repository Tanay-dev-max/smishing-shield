"""SMiShing Shield v2 - Streamlit app.   Run:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import RESULTS_DIR
from src.explainers import highlight_html, lime_explain, shap_explain
from src.predictor import analyze_sources, available_models

st.set_page_config(page_title="SMiShing Shield", page_icon="🛡️", layout="wide")

SAMPLES = {
    "-- pick an example --": "",
    "Fake KYC (English)": "Dear customer, your SBI account will be blocked today. Complete KYC update now: http://sbi-kyc-update.xyz/verify",
    "Lottery (Hinglish)": "Badhai ho! Aapne KBC lucky draw mein Rs 25,00,000 jeeta hai. Inaam paane ke liye +91 9876543210 par WhatsApp karo.",
    "KYC (Hindi)": "प्रिय ग्राहक, आपका SBI खाता आज रात बंद हो जाएगा। तुरंत केवाईसी अपडेट करें: http://bit.ly/kyc9x2",
    "Electricity cut (Tamil)": "நிலுவை கட்டணம் காரணமாக உங்கள் மின் இணைப்பு இன்று இரவு 9.30 மணிக்கு துண்டிக்கப்படும். உடனே தொடர்பு கொள்ளவும் 9876543210.",
    "Evasion attack (leet + spaced)": "Dear cust0mer, your acc0unt is b l o c k e d. Upd4te K Y C n0w: hxxp://sbi-kyc[.]xyz/verify",
    "Genuine OTP": "482913 is your OTP for login to your account. Do not share it with anyone. Valid for 10 minutes.",
    "Genuine bank debit alert": "Rs 1,250.00 debited from A/c XX4821 on 12-10-26 at AMAZON PAY. Avl Bal Rs 18,430.55.",
    "Genuine delivery (Hinglish)": "Aapka Amazon order kal tak deliver ho jayega. Track karein: amazon.in/orders. Delivery agent aapko call karega.",
}
VERDICT_STYLE = {"SCAM": ("#e34948", "🚨"), "SUSPICIOUS": ("#b87a00", "⚠️"),
                 "SAFE": ("#188a62", "✅"), "UNCERTAIN": ("#52514e", "❔")}


@st.cache_resource(show_spinner="Loading model...")
def load_model(name):
    return available_models()[name]()


def results_file(name):
    p = RESULTS_DIR / name
    return p if p.exists() else None


def show_image(name, caption=None):
    p = results_file(name)
    if p:
        st.image(str(p), caption=caption)


def show_csv(name, **kw):
    p = results_file(name)
    if p:
        st.dataframe(pd.read_csv(p), hide_index=True, **kw)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🛡️ SMiShing Shield")
page = st.sidebar.radio("Go to", ["Detect", "Model comparison", "LIME vs SHAP", "Research results", "About"])
models = available_models()
if not models:
    st.error("No trained model found. Run `python train_models.py` first.")
    st.stop()
model_name = st.sidebar.selectbox("Model used for detection", list(models))
pipe = load_model(model_name)


# ---------------------------------------------------------------- DETECT
def page_detect():
    st.header("Multimodal scam detector")
    st.caption("Give it any combination of text, a screenshot and a voice note. Text, link and QR evidence is "
               "fused into one risk score. Works for English, Hindi, Tamil, Hinglish and Tanglish.")
    c_text, c_img, c_aud = st.columns([1.3, 1, 1])
    sources, qr_result = [], None

    with c_text:
        ex = st.selectbox("Try an example", list(SAMPLES))
        text = st.text_area("Message text", value=SAMPLES[ex], height=150, key=f"txt_{ex}")
        if text.strip():
            sources.append((text, "typed text", None, "text"))

    with c_img:
        up = st.file_uploader("Screenshot (optional)", type=["png", "jpg", "jpeg", "webp"])
        if up:
            img = Image.open(up)
            st.image(img, width=240)
            key = f"img_{up.name}_{up.size}"
            if key not in st.session_state:
                try:
                    from src.ocr_module import extract_with_confidence
                    from src.qr_module import analyze_qr

                    with st.spinner("Reading screenshot..."):
                        st.session_state[key] = (extract_with_confidence(img), analyze_qr(img))
                except RuntimeError as e:
                    st.session_state[key] = (None, None)
                    st.error(str(e))
            ocr, qr_result = st.session_state[key]
            if ocr:
                st.caption(f"OCR confidence: **{ocr['confidence']:.0%}** · languages: {ocr['languages']}")
                ocr_text = st.text_area("Text read from image (edit if wrong)", ocr["text"], height=110, key=key + "_t")
                if ocr_text.strip():
                    sources.append((ocr_text, "screenshot (OCR)", ocr["confidence"], "image"))
            if qr_result and qr_result["found"]:
                st.warning("QR code found in the image: " + " | ".join(qr_result["payloads"]))

    with c_aud:
        au = st.file_uploader("Voice note (optional)", type=["wav", "mp3", "m4a", "ogg", "opus", "flac"])
        if au:
            st.audio(au)
            key = f"aud_{au.name}_{au.size}"
            if key not in st.session_state:
                try:
                    from src.voice_module import transcribe_detailed

                    with st.spinner("Transcribing (first run downloads a speech model)..."):
                        st.session_state[key] = transcribe_detailed(au.getvalue(), "." + au.name.rsplit(".", 1)[-1])
                except RuntimeError as e:
                    st.session_state[key] = None
                    st.error(str(e))
                except Exception as e:
                    st.session_state[key] = None
                    st.error(f"Could not transcribe this audio: {e}")
            tr = st.session_state.get(key)
            if tr:
                st.caption(f"Spoken language: **{tr['language']}** · confidence {tr['confidence']:.0%}")
                tr_text = st.text_area("Transcript (edit if needed)", tr["text"], height=110, key=key + "_t")
                if tr_text.strip():
                    sources.append((tr_text, "voice note (transcript)", tr["confidence"], "audio"))

    if st.button("Analyze", type="primary", disabled=not (sources or (qr_result and qr_result["found"]))):
        st.session_state["result"] = {"sources": sources, **analyze_sources(pipe, sources, qr=qr_result)}
        st.session_state.pop("lime", None)
        st.session_state.pop("shap", None)

    res = st.session_state.get("result")
    if not res:
        return
    show_result(res)


def show_result(res):
    color, icon = VERDICT_STYLE[res["verdict"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"### {icon} <span style='color:{color}'>{res['verdict']}</span>", unsafe_allow_html=True)
    c2.metric("Fused risk score", f"{res['risk']:.0%}")
    c3.metric("Language", res["language_name"])
    c4.metric("Link risk", res["url_report"]["level"])
    st.progress(min(1.0, res["risk"]))
    for w in res["warnings"]:
        st.warning(w)

    st.subheader("Evidence from each modality")
    ev = pd.DataFrame(res["evidence"]).rename(columns={
        "signal": "Signal", "raw": "Raw probability", "weight": "Reliability weight", "used": "Used in fusion"})
    st.dataframe(ev, hide_index=True)
    st.caption("Fused risk = 1 − Π(1 − p). One strong signal (a look-alike bank link, a UPI pay-QR) is enough; "
               "weak signals add up. Low OCR / audio confidence reduces a text signal's weight.")

    if res["qr"] and res["qr"]["found"]:
        with st.expander("QR code analysis", expanded=True):
            for f in res["qr"]["findings"]:
                st.write("• " + f)
    if res["url_report"]["urls"]:
        with st.expander("Link analysis", expanded=res["url_report"]["level"] in ("Medium", "High")):
            for r in res["url_report"]["reasons"] or ["No obvious red flags in the link."]:
                st.write("• " + r)

    primary = next((s[0] for s in res["sources"] if s[0].strip()), "")
    if not primary:
        return
    st.subheader("Why? Explainable AI (on the first text source)")
    method = st.radio("Explanation method", ["LIME", "SHAP", "Both"], horizontal=True)
    st.caption("🔴 pushes towards SCAM   🟢 pushes towards SAFE   (hover a word to see its weight)")
    with st.spinner("Computing explanation..."):
        if method in ("LIME", "Both"):
            if "lime" not in st.session_state:
                st.session_state["lime"] = lime_explain(pipe, primary)
            show_expl("LIME", primary, st.session_state["lime"])
        if method in ("SHAP", "Both"):
            if "shap" not in st.session_state:
                st.session_state["shap"] = shap_explain(pipe, primary)
            show_expl("SHAP", primary, st.session_state["shap"])


def show_expl(title, text, pairs):
    st.markdown(f"**{title}**")
    st.markdown(highlight_html(text, pairs), unsafe_allow_html=True)
    top = sorted(pairs, key=lambda p: abs(p[1]), reverse=True)[:8]
    st.bar_chart(pd.DataFrame(top, columns=["word", "weight"]).set_index("word"), horizontal=True)


# ---------------------------------------------------------------- COMPARISON
def page_models():
    st.header("Model comparison")
    csv = results_file("metrics.csv")
    if not csv:
        return st.info("Run `python train_models.py` to generate results.")
    df = pd.read_csv(csv)
    num = [c for c in ("Accuracy", "Precision", "Recall", "F1") if c in df]
    st.dataframe(df.style.highlight_max(subset=num, color="#cfe8d8"), hide_index=True)
    st.caption("Same held-out test set for every model. It contains scam and genuine message TYPES that never appear "
               "in training (all five languages), so it is a generalisation test, not a memorisation test.")
    tabs = st.tabs(["F1 ranking", "F1 by language", "Confusion matrices", "Bootstrap CI + significance"])
    with tabs[0]:
        show_image("metrics_bar.png")
    with tabs[1]:
        show_image("f1_by_language.png")
        show_csv("metrics_by_language.csv")
    with tabs[2]:
        show_image("confusion_matrices.png")
    with tabs[3]:
        show_csv("research_bootstrap_ci.csv")
        show_csv("research_significance.csv")


def page_xai():
    st.header("LIME vs SHAP")
    js = results_file("xai_summary.json")
    if not js:
        return st.info("Run `python explain_compare.py` to generate the experiment.")
    s = json.loads(js.read_text())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Messages explained", s["n_messages"])
    c2.metric("Top-5 word agreement", f"{s['mean_top5_agreement_jaccard']:.0%}")
    c3.metric("Faster", s["faster_method"])
    c4.metric("More faithful", s["more_faithful_method"])
    st.table(pd.DataFrame({
        "Method": ["LIME", "SHAP"],
        "Mean time per explanation (s)": [s["lime_mean_time_s"], s["shap_mean_time_s"]],
        "Mean probability drop after deleting top-3 words": [s["lime_mean_prob_drop_top3"], s["shap_mean_prob_drop_top3"]],
    }))
    st.caption("Faithfulness = how much the scam probability falls when the words an explainer calls important are removed. "
               "A larger drop means the explanation points at words the model truly uses.")
    if "by_language" in s:
        st.markdown("**By language**")
        st.dataframe(pd.DataFrame(s["by_language"]).T.rename_axis("language").reset_index())
    show_image("xai_example.png")
    if results_file("xai_comparison.csv"):
        with st.expander("Per-message results"):
            show_csv("xai_comparison.csv")


def page_research():
    st.header("Research results")
    st.caption("Generated by `research_experiments.py` and `multimodal_eval.py` - every number is measured on this machine.")
    if not results_file("research_summary.json"):
        return st.info("Run `python research_experiments.py` to generate these results.")
    tabs = st.tabs(["Adversarial robustness", "Cross-lingual", "Ablation", "Unseen scenarios", "Fusion", "Screenshots + QR"])
    with tabs[0]:
        st.markdown("Evasion tricks scammers use (look-alike letters, spaced letters, zero-width characters, defanged links) "
                    "versus three defences.")
        show_image("research_adversarial.png")
        show_csv("research_adversarial.csv")
        show_csv("research_adversarial_clean_f1.csv")
    with tabs[1]:
        show_image("research_crosslingual.png")
        show_csv("research_crosslingual.csv")
        st.markdown("**Cross-domain**")
        show_csv("research_crossdomain.csv")
    with tabs[2]:
        show_image("research_ablation.png")
        show_csv("research_ablation.csv")
    with tabs[3]:
        show_image("research_leave_scenario_out.png")
        show_csv("research_leave_scenario_out.csv")
    with tabs[4]:
        show_csv("research_fusion.csv")
        st.markdown("**Link-swap test** (same genuine text, malicious vs legitimate link appended)")
        show_csv("research_fusion_linkswap.csv")
    with tabs[5]:
        show_image("multimodal_ocr.png")
        show_csv("multimodal_ocr.csv")
        st.markdown("**QR / quishing detection**")
        show_csv("multimodal_qr.csv")


def page_about():
    st.header("About")
    st.markdown("""
**Pipeline:** text / screenshot (Tesseract OCR + QR decoder) / voice note (Whisper) →
anti-evasion normaliser → multilingual NLP preprocessing (word + character TF-IDF n-grams) →
classifier (Naive Bayes, Logistic Regression, linear SVM, Random Forest; XLM-R / MuRIL when trained in Colab) →
link analysis → **noisy-OR fusion** → LIME / SHAP explanation → verdict (SCAM / SUSPICIOUS / SAFE / UNCERTAIN).

**NLP vs ML:** NLP turns language into numbers (cleaning, tokenising, TF-IDF / embeddings);
the ML model learns from those numbers to decide scam vs safe.

**Limitations (be upfront about these):**
- Real data: only the UCI SMS Spam Collection (English). The Hindi / Tamil / Hinglish / Tanglish messages are
  **author-written templates**, not collected scams, so scores on them show generalisation to unseen *templates*,
  not field accuracy. Hindi / Tamil wording should be validated by native speakers.
- The classical models often flag genuine Hindi / Tamil messages as scams (see *Unseen scenarios*).
- Hindi / Tamil OCR needs the `hin` / `tam` Tesseract language packs; voice notes need a Whisper model download.
  Both paths exist but were not benchmarked offline.
- Fusion weights are a transparent rule, not a trained model (no labelled multimodal scam dataset exists).
- Decision-support only. Never share OTPs, whatever the verdict.
""")


{"Detect": page_detect, "Model comparison": page_models, "LIME vs SHAP": page_xai,
 "Research results": page_research, "About": page_about}[page]()
