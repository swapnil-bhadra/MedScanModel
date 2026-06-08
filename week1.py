"""
Week 1 — MedScan BioMistral
─────────────────────────────
Uses BioMistral-7B (already fine-tuned on medical data).
No training needed — download and run immediately.

Run:
    streamlit run week1_app.py
"""

import streamlit as st
import torch
import json
import io
import re
from datetime import datetime
from pathlib import Path

try:
    import pypdf
    PDF_OK = True
except ImportError:
    PDF_OK = False

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedScan AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@600;700&family=Source+Sans+3:wght@300;400;600&family=Source+Code+Pro:wght@400;500&display=swap');

:root {
  --bg:#ffffff; --surface:#f8fafc; --border:#e2e8f0;
  --text:#0f172a; --muted:#475569;
  --teal:#0d9488; --teal-lt:#f0fdfa; --teal-dk:#0f766e;
  --red-lt:#fef2f2; --amber-lt:#fffbeb; --green-lt:#f0fdf4; --blue-lt:#eff6ff;
}
html,body,[class*="css"]{ font-family:'Source Sans 3',sans-serif; background:var(--bg)!important; color:var(--text)!important; }
.stApp{ background:var(--bg)!important; }
section[data-testid="stSidebar"]{ background:#f8fafc!important; border-right:2px solid #e2e8f0!important; }
section[data-testid="stSidebar"] *{ color:#0f172a!important; }
section[data-testid="stSidebar"] .stButton>button{ background:var(--teal)!important; color:#fff!important; }
.stTextInput input,.stTextArea textarea{ background:#fff!important; border:1.5px solid #94a3b8!important; color:#0f172a!important; border-radius:8px!important; }
.stButton>button{ background:var(--teal)!important; color:#fff!important; border:none!important; border-radius:8px!important; font-weight:600!important; padding:0.55rem 1.6rem!important; }
.stButton>button:hover{ background:var(--teal-dk)!important; }
section[data-testid="stFileUploadDropzone"]{ background:#f0fdfb!important; border:2px dashed #5eead4!important; border-radius:10px!important; }
section[data-testid="stFileUploadDropzone"] *{ color:#0f172a!important; }
.stTabs [data-baseweb="tab-list"]{ border-bottom:2px solid #e2e8f0!important; }
.stTabs [data-baseweb="tab"]{ font-weight:600!important; color:#475569!important; }
.stTabs [aria-selected="true"]{ color:var(--teal)!important; border-bottom:2px solid var(--teal)!important; background:var(--teal-lt)!important; }
.stRadio label,.stCheckbox label,label[data-testid],p,span{ color:#0f172a!important; }

.page-title{ font-family:'Lora',serif; font-size:2rem; font-weight:700; color:#0f172a!important; }
.page-sub{ font-size:0.8rem; color:#475569!important; letter-spacing:0.06em; text-transform:uppercase; }
.section-label{ font-family:'Source Code Pro',monospace; font-size:0.62rem; letter-spacing:0.18em; text-transform:uppercase; color:#64748b!important; border-bottom:1px solid #e2e8f0; padding-bottom:0.35rem; margin:1.4rem 0 0.8rem; }
.disclaimer{ background:#fffbeb; border:1px solid #fde68a; border-left:4px solid #d97706; border-radius:8px; padding:0.8rem 1rem; font-size:0.82rem; color:#78350f!important; margin-bottom:1.2rem; }
.model-info{ background:#f0fdf4; border:1px solid #86efac; border-radius:10px; padding:0.9rem 1.1rem; font-size:0.82rem; color:#14532d!important; margin-bottom:0.5rem; }
.answer-box{ background:#f8fafc; border:1px solid #e2e8f0; border-top:3px solid var(--teal); border-radius:10px; padding:1.4rem; font-size:0.93rem; line-height:1.75; color:#1e293b!important; }
.param-card{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:1.1rem 1.3rem; margin-bottom:0.8rem; box-shadow:0 1px 4px rgba(0,0,0,0.06); }
.badge{ display:inline-flex; align-items:center; padding:0.2rem 0.75rem; border-radius:20px; font-family:'Source Code Pro',monospace; font-size:0.65rem; font-weight:600; }
.badge-normal    { background:#f0fdf4; color:#15803d!important; border:1px solid #86efac; }
.badge-high      { background:#fef2f2; color:#b91c1c!important; border:1px solid #fca5a5; }
.badge-low       { background:#eff6ff; color:#1d4ed8!important; border:1px solid #93c5fd; }
.badge-borderline{ background:#fffbeb; color:#92400e!important; border:1px solid #fcd34d; }
.empty-state{ text-align:center; padding:3.5rem; color:#94a3b8!important; font-family:'Source Code Pro',monospace; font-size:0.72rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
for k, v in {"model": None, "tokenizer": None, "loaded": False,
              "result": "", "history": [], "patient": ""}.items():
    if k not in st.session_state:
        st.session_state[k] = v

MODEL_NAME = "BioMistral/BioMistral-7B"
MODEL_DIR  = Path("biomistral_model")


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL LOADER
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, PeftConfig
    import torch

    # Use local fine-tuned model if available, else download BioMistral
    if (MODEL_DIR / "config.json").exists():
        load_path = str(MODEL_DIR)
        st.toast("Loading fine-tuned model from disk…")
    else:
        load_path = MODEL_NAME
        st.toast("Downloading BioMistral-7B (~14GB)… first run takes time.")

    tokenizer = AutoTokenizer.from_pretrained(load_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForCausalLM.from_pretrained(
        load_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        load_in_8bit=torch.cuda.is_available(),   # 8-bit only on GPU
    )
    if not torch.cuda.is_available():
        model = model.to(device)

    model.eval()
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
#  INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def analyse(report_text: str, patient: str) -> str:
    model, tokenizer = st.session_state.model, st.session_state.tokenizer

    prompt = f"""### Instruction:
You are an expert clinical pathologist. Analyse the following medical lab report{' for ' + patient if patient else ''}.

For EVERY parameter that is abnormal (HIGH, LOW, or BORDERLINE), provide:
1. STATUS — state if it is High, Low, or Borderline and by how much
2. CAUSE — explain the most likely medical reasons why this value is abnormal
3. HEALTH EFFECTS — describe what this means for the patient's health and body
4. REMEDY — give specific, actionable steps to correct this (diet, medication, lifestyle, follow-up tests)

For normal parameters, just list them as normal at the end.
Be clear, structured, and use plain language alongside medical terms.

Medical Report:
{report_text[:1500]}

### Response:
"""

    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens   = 800,
            temperature      = 0.2,
            top_p            = 0.9,
            repetition_penalty = 1.3,
            do_sample        = True,
            pad_token_id     = tokenizer.eos_token_id,
            eos_token_id     = tokenizer.eos_token_id,
        )

    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def extract_pdf(file_bytes: bytes) -> str:
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    return "\n\n".join(p.extract_text() or "" for p in reader.pages)


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<div style='padding:0.5rem 0 0.8rem'>
  <div style='font-family:Lora,serif;font-size:1.2rem;font-weight:700;color:#0d9488'>🩺 MedScan AI</div>
  <div style='font-family:Source Code Pro,monospace;font-size:0.6rem;color:#64748b;letter-spacing:0.12em'>LOCAL · OFFLINE · NO API KEY</div>
</div>
""", unsafe_allow_html=True)

    # Model status
    if MODEL_DIR.exists():
        st.markdown('<div class="model-info">✔ Fine-tuned model found on disk<br>Using: <b>medscan_finetuned</b></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="model-info">📥 Will download <b>BioMistral-7B</b><br>First load: ~14GB download</div>',
                    unsafe_allow_html=True)

    if not st.session_state.loaded:
        if st.button("🔄 Load Model"):
            with st.spinner("Loading model into GPU memory…"):
                try:
                    m, t = load_model()
                    st.session_state.model    = m
                    st.session_state.tokenizer = t
                    st.session_state.loaded   = True
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.markdown('<span style="color:#16a34a;font-size:0.85rem;font-weight:600">✔ Model loaded in memory</span>',
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Patient Name** *(optional)*")
    st.session_state.patient = st.text_input(
        "Patient", value=st.session_state.patient,
        placeholder="e.g. Swapnil Bhadra", label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("""
<div style='font-size:0.78rem;color:#475569;line-height:1.8'>
  <b>Steps</b><br>
  1. Click Load Model<br>
  2. Upload PDF or paste report<br>
  3. Click Analyse<br>
  4. View detailed breakdown
</div>""", unsafe_allow_html=True)

    if st.session_state.history:
        st.markdown("---")
        if st.button("🗑 Clear History"):
            st.session_state.history = []
            st.session_state.result  = ""
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='display:flex;align-items:center;gap:14px;padding:1rem 0 0.8rem;border-bottom:2px solid #e2e8f0;margin-bottom:1.2rem'>
  <div style='font-size:2.4rem'>🩺</div>
  <div>
    <div class='page-title'>MedScan AI</div>
    <div class='page-sub'>Medical Report Analyser · BioMistral-7B · Fully Offline</div>
  </div>
</div>""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
  ⚠️ <b>Medical Disclaimer:</b> For educational purposes only.
  Does not replace professional medical advice. Consult a qualified physician.
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["  📋  Upload Report  ", "  🔬  Results  ", "  🕘  History  "])

# ══════════════════════════════════════════════════════
#  TAB 1 — INPUT
# ══════════════════════════════════════════════════════
with tab1:
    if not st.session_state.loaded:
        st.info("👈 Load the model from the sidebar first.")

    mode = st.radio("Input", ["Upload PDF", "Paste Text"], horizontal=True,
                    label_visibility="collapsed")
    report_text = ""

    if mode == "Upload PDF":
        st.markdown('<div class="section-label">Upload PDF</div>', unsafe_allow_html=True)
        f = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")
        if f and PDF_OK:
            report_text = extract_pdf(f.read())
            if report_text.strip():
                st.success(f"✔ {len(report_text.split())} words extracted")
                with st.expander("Preview"):
                    st.text(report_text[:800] + "…")
    else:
        st.markdown('<div class="section-label">Paste report text</div>', unsafe_allow_html=True)
        report_text = st.text_area("Report", height=300,
                                   placeholder="Paste your lab report here…",
                                   label_visibility="collapsed")

    st.markdown("---")
    col1, col2 = st.columns([1, 3])
    with col1:
        go = st.button("🔬 Analyse", disabled=not (report_text.strip() and st.session_state.loaded))
    with col2:
        if not st.session_state.loaded:
            st.markdown('<span style="color:#dc2626;font-size:0.82rem">⚠ Load model first</span>', unsafe_allow_html=True)
        elif not report_text.strip():
            st.markdown('<span style="color:#d97706;font-size:0.82rem">Add a report above</span>', unsafe_allow_html=True)
        else:
            st.markdown(f'<span style="color:#16a34a;font-size:0.82rem">✔ Ready — {len(report_text.split())} words</span>', unsafe_allow_html=True)

    if go:
        with st.spinner("🧬 Analysing with BioMistral… (30–90 seconds)"):
            out = analyse(report_text, st.session_state.patient)
        st.session_state.result = out
        st.session_state.history.insert(0, {
            "ts":      datetime.now().strftime("%d %b %Y %H:%M"),
            "patient": st.session_state.patient or "Unknown",
            "result":  out,
        })
        st.success("✔ Done! See Results tab.")
        st.rerun()

# ══════════════════════════════════════════════════════
#  TAB 2 — RESULTS
# ══════════════════════════════════════════════════════
with tab2:
    if not st.session_state.result:
        st.markdown('<div class="empty-state"><div style="font-size:2rem;margin-bottom:0.8rem">🔬</div>NO RESULTS YET<br><br>Upload a report and click Analyse.</div>',
                    unsafe_allow_html=True)
    else:
        patient_disp = st.session_state.patient or "Patient"
        st.markdown(f"""
<div style='background:linear-gradient(135deg,#0f766e,#0d9488);border-radius:14px;
            padding:1.2rem 1.6rem;color:#fff;margin-bottom:1.2rem'>
  <div style='font-family:Lora,serif;font-size:1.2rem;font-weight:700'>
    🧬 Analysis — {patient_disp}
  </div>
  <div style='font-size:0.78rem;opacity:0.85;margin-top:4px'>
    Generated by BioMistral-7B · Local Model
  </div>
</div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-label">Diagnostic Report</div>', unsafe_allow_html=True)

        # Render each section with colour coding
        result = st.session_state.result
        sections = re.split(r'\n(?=[A-Z][A-Z\s/]+—)', result)

        for section in sections:
            if not section.strip():
                continue

            # Detect type for border colour
            first_line = section.split('\n')[0].upper()
            if '— HIGH' in first_line or 'HIGH' in first_line[:30]:
                border = "#dc2626"
                bg     = "#fef2f2"
            elif '— LOW' in first_line or 'LOW' in first_line[:30]:
                border = "#2563eb"
                bg     = "#eff6ff"
            elif 'BORDERLINE' in first_line or 'BORDER' in first_line[:30]:
                border = "#d97706"
                bg     = "#fffbeb"
            elif 'NORMAL' in first_line[:50]:
                border = "#16a34a"
                bg     = "#f0fdf4"
            else:
                border = "#0d9488"
                bg     = "#f8fafc"

            formatted = section.replace('\n', '<br>')
            st.markdown(f"""
<div style='background:{bg};border:1px solid #e2e8f0;border-left:4px solid {border};
            border-radius:10px;padding:1rem 1.2rem;margin-bottom:0.8rem;
            font-size:0.9rem;color:#1e293b;line-height:1.7'>
  {formatted}
</div>""", unsafe_allow_html=True)

        st.download_button(
            "⬇ Download Analysis",
            data=f"MedScan Analysis — {patient_disp}\n"
                 f"Date: {datetime.now().strftime('%d %b %Y %H:%M')}\n\n"
                 f"{st.session_state.result}",
            file_name=f"medscan_{patient_disp.replace(' ','_')}_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
        )

        st.markdown("""
<div style='margin-top:1rem;padding:0.8rem;background:#f8fafc;border:1px solid #e2e8f0;
            border-radius:8px;font-size:0.75rem;color:#94a3b8'>
  ⚠️ AI-generated analysis for educational purposes only. Consult a physician for medical decisions.
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  TAB 3 — HISTORY
# ══════════════════════════════════════════════════════
with tab3:
    if not st.session_state.history:
        st.markdown('<div class="empty-state"><div style="font-size:2rem;margin-bottom:0.8rem">🕘</div>NO HISTORY YET</div>',
                    unsafe_allow_html=True)
    else:
        for i, item in enumerate(st.session_state.history):
            col_info, col_btn = st.columns([4, 1])
            with col_info:
                st.markdown(f"""
<div style='background:#fff;border:1px solid #e2e8f0;border-radius:10px;
            padding:0.9rem 1.1rem;margin-bottom:0.5rem'>
  <div style='font-family:Lora,serif;font-weight:700;color:#0f172a'>{item["patient"]}</div>
  <div style='font-family:Source Code Pro,monospace;font-size:0.62rem;color:#94a3b8'>{item["ts"]}</div>
  <div style='font-size:0.8rem;color:#64748b;margin-top:4px'>{item["result"][:120]}…</div>
</div>""", unsafe_allow_html=True)
            with col_btn:
                if st.button("Load", key=f"h{i}"):
                    st.session_state.result  = item["result"]
                    st.session_state.patient = item["patient"]
                    st.rerun()