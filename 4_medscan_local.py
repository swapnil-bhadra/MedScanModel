"""
Step 4 — MedScan Local: Streamlit app using YOUR trained model
──────────────────────────────────────────────────────────────
Runs 100% offline — no API key required.
Loads medscan_model/ and analyses uploaded medical reports.

Run:
  streamlit run 4_medscan_local.py
"""

import streamlit as st
import json
import io
import re
import sys
import subprocess
from pathlib import Path
from datetime import datetime

# ── install deps if missing ───────────────────────────────────────────────────
def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs, "-q"])

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, PeftConfig
    ML_OK = True
except ImportError:
    ML_OK = False

try:
    import pypdf
    PDF_OK = True
except ImportError:
    PDF_OK = False

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedScan Local",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@600;700&family=Source+Sans+3:wght@300;400;600&family=Source+Code+Pro:wght@400;500&display=swap');

:root {
  --bg: #f5f7fa; --surface: #fff; --border: #e2e8f0;
  --text: #1a2233; --muted: #64748b;
  --teal: #0d9488; --teal-lt: #ccfbf1;
  --crimson: #dc2626; --crim-lt: #fee2e2;
  --amber: #d97706; --amber-lt: #fef3c7;
  --green: #16a34a; --green-lt: #dcfce7;
  --blue: #2563eb; --blue-lt: #dbeafe;
}
html, body, [class*="css"] {
  font-family: 'Source Sans 3', sans-serif;
  background: var(--bg); color: var(--text);
}
.stApp { background: var(--bg); }
section[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
.stTextInput input, .stTextArea textarea {
  background: var(--surface) !important; border: 1.5px solid var(--border) !important;
  color: var(--text) !important; border-radius: 8px !important; font-size: 0.92rem !important;
}
.stButton > button {
  background: var(--teal) !important; color: #fff !important;
  border: none !important; border-radius: 8px !important;
  font-weight: 600 !important; padding: 0.55rem 1.6rem !important;
  box-shadow: 0 2px 8px rgba(13,148,136,0.18) !important;
}
.stButton > button:hover { background: #0f766e !important; }
section[data-testid="stFileUploadDropzone"] {
  background: #f0fdfb !important; border: 2px dashed #5eead4 !important; border-radius: 10px !important;
}
.stTabs [data-baseweb="tab-list"] { border-bottom: 2px solid var(--border); }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 0.85rem; color: var(--muted) !important; }
.stTabs [aria-selected="true"] { color: var(--teal) !important; border-bottom: 2px solid var(--teal) !important; background: var(--teal-lt) !important; }

.page-title { font-family: 'Lora',serif; font-size: 2rem; font-weight: 700; color: var(--text); }
.page-sub   { font-size: 0.8rem; color: var(--muted); letter-spacing: 0.06em; text-transform: uppercase; }
.section-label {
  font-family: 'Source Code Pro', monospace; font-size: 0.62rem;
  letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted);
  border-bottom: 1px solid var(--border); padding-bottom: 0.35rem; margin: 1.4rem 0 0.8rem;
}
.disclaimer {
  background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid var(--amber);
  border-radius: 8px; padding: 0.8rem 1rem; font-size: 0.8rem; color: #92400e; margin-bottom: 1.2rem;
}
.model-info {
  background: var(--teal-lt); border: 1px solid #99f6e4; border-radius: 10px;
  padding: 0.9rem 1.1rem; font-size: 0.82rem; color: #134e4a; margin-bottom: 0.5rem;
}
.param-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 1.1rem 1.3rem; margin-bottom: 0.8rem;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}
.param-name  { font-family: 'Lora',serif; font-size: 1rem; font-weight: 600; }
.param-value { font-family: 'Source Code Pro',monospace; font-size: 0.88rem; color: var(--muted); }
.param-range { font-family: 'Source Code Pro',monospace; font-size: 0.7rem; color: #94a3b8; }
.badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 0.2rem 0.75rem; border-radius: 20px;
  font-family: 'Source Code Pro',monospace; font-size: 0.65rem; letter-spacing: 0.08em;
}
.badge-normal     { background: var(--green-lt); color: #15803d; border: 1px solid #86efac; }
.badge-high       { background: var(--crim-lt);  color: #b91c1c; border: 1px solid #fca5a5; }
.badge-low        { background: var(--blue-lt);  color: #1d4ed8; border: 1px solid #93c5fd; }
.badge-borderline { background: var(--amber-lt); color: #92400e; border: 1px solid #fcd34d; }
.detail-label { font-family: 'Source Code Pro',monospace; font-size: 0.6rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); }
.detail-text  { font-size: 0.88rem; color: #334155; line-height: 1.55; }
.answer-box {
  background: #f8fafc; border: 1px solid var(--border); border-top: 3px solid var(--teal);
  border-radius: 10px; padding: 1.4rem; font-size: 0.93rem; line-height: 1.75; color: #334155;
}
.empty-state {
  text-align: center; padding: 3.5rem; color: #94a3b8;
  font-family: 'Source Code Pro',monospace; font-size: 0.72rem; letter-spacing: 0.1em;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
for k, v in {"model": None, "tokenizer": None, "model_loaded": False,
              "analysis_text": "", "history": [], "patient_name": ""}.items():
    if k not in st.session_state:
        st.session_state[k] = v

MODEL_DIR = Path("medscan_model")


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(model_dir: str):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, PeftConfig

    config    = PeftConfig.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = AutoModelForCausalLM.from_pretrained(
        config.base_model_name_or_path,
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    base  = base.to(device)
    model = PeftModel.from_pretrained(base, model_dir)
    model = model.merge_and_unload()
    model = model.to(device)
    model.eval()
    return model, tokenizer

def generate_analysis(report_text: str, patient_name: str) -> str:
    import torch
    model, tokenizer = st.session_state.model, st.session_state.tokenizer

    instruction = (
        f"You are a clinical pathologist. Analyse the following medical report"
        f"{' for ' + patient_name if patient_name else ''} "
        f"and provide a detailed breakdown of each parameter: "
        f"state whether it is NORMAL or ABNORMAL, explain what each value means, "
        f"give possible reasons for any abnormalities, describe the health effects, "
        f"and recommend specific steps to correct them.\n\n"
        f"Medical Report:\n{report_text[:1200]}"
    )

    prompt  = f"### Instruction:\n{instruction}\n\n### Response:\n"
    inputs  = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs  = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens = 512,
            temperature    = 0.3,
            top_p          = 0.85,
            do_sample      = True,
            pad_token_id   = tokenizer.eos_token_id,
            eos_token_id   = tokenizer.eos_token_id,
        )

    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def extract_pdf_text(file_bytes: bytes) -> str:
    import pypdf, io
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    return "\n\n".join(p.extract_text() or "" for p in reader.pages)


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@600;700&family=Source+Sans+3:wght@300;400;600&family=Source+Code+Pro:wght@400;500&display=swap');

:root {
  --bg:        #ffffff;
  --surface:   #f8fafc;
  --surface2:  #f1f5f9;
  --border:    #cbd5e1;
  --text:      #0f172a;
  --muted:     #475569;
  --teal:      #0d9488;
  --teal-lt:   #f0fdfa;
  --teal-dk:   #0f766e;
  --crimson:   #dc2626;
  --crim-lt:   #fef2f2;
  --amber:     #d97706;
  --amber-lt:  #fffbeb;
  --green:     #16a34a;
  --green-lt:  #f0fdf4;
  --blue:      #2563eb;
  --blue-lt:   #eff6ff;
}

html, body, [class*="css"] {
  font-family: 'Source Sans 3', sans-serif;
  background: var(--bg) !important;
  color: var(--text) !important;
}
.stApp { background: var(--bg) !important; }

/* ── sidebar ── */
section[data-testid="stSidebar"] {
  background: #f8fafc !important;
  border-right: 2px solid #e2e8f0 !important;
}
section[data-testid="stSidebar"] * {
  color: #0f172a !important;
}
section[data-testid="stSidebar"] .stButton > button {
  background: var(--teal) !important;
  color: #ffffff !important;
}

/* ── inputs ── */
.stTextInput input, .stTextArea textarea {
  background: #ffffff !important;
  border: 1.5px solid #94a3b8 !important;
  color: #0f172a !important;
  border-radius: 8px !important;
  font-size: 0.92rem !important;
}
.stTextArea textarea::placeholder { color: #94a3b8 !important; }

/* ── buttons ── */
.stButton > button {
  background: var(--teal) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  padding: 0.55rem 1.6rem !important;
  box-shadow: 0 2px 8px rgba(13,148,136,0.2) !important;
}
.stButton > button:hover {
  background: var(--teal-dk) !important;
}

/* ── file uploader ── */
section[data-testid="stFileUploadDropzone"] {
  background: #f0fdfb !important;
  border: 2px dashed #5eead4 !important;
  border-radius: 10px !important;
  color: #0f172a !important;
}
section[data-testid="stFileUploadDropzone"] * {
  color: #0f172a !important;
}

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] {
  border-bottom: 2px solid #e2e8f0 !important;
  background: transparent !important;
}
.stTabs [data-baseweb="tab"] {
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  color: #475569 !important;
  background: transparent !important;
}
.stTabs [aria-selected="true"] {
  color: var(--teal) !important;
  border-bottom: 2px solid var(--teal) !important;
  background: var(--teal-lt) !important;
}

/* ── radio buttons ── */
.stRadio label { color: #0f172a !important; }
.stRadio div   { color: #0f172a !important; }

/* ── checkboxes & labels ── */
.stCheckbox label  { color: #0f172a !important; }
label[data-testid] { color: #0f172a !important; }
p, span, div       { color: inherit; }

/* ── expander ── */
.streamlit-expanderHeader { color: #0f172a !important; }

/* ── select box ── */
.stSelectbox div { color: #0f172a !important; }

/* ── custom classes ── */
.page-title {
  font-family: 'Lora', serif;
  font-size: 2rem;
  font-weight: 700;
  color: #0f172a !important;
}
.page-sub {
  font-size: 0.8rem;
  color: #475569 !important;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.section-label {
  font-family: 'Source Code Pro', monospace;
  font-size: 0.62rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: #64748b !important;
  border-bottom: 1px solid #e2e8f0;
  padding-bottom: 0.35rem;
  margin: 1.4rem 0 0.8rem;
}
.disclaimer {
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-left: 4px solid #d97706;
  border-radius: 8px;
  padding: 0.8rem 1rem;
  font-size: 0.82rem;
  color: #78350f !important;
  margin-bottom: 1.2rem;
}
.model-info {
  background: #f0fdf4;
  border: 1px solid #86efac;
  border-radius: 10px;
  padding: 0.9rem 1.1rem;
  font-size: 0.82rem;
  color: #14532d !important;
  margin-bottom: 0.5rem;
}
.param-card {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 1.1rem 1.3rem;
  margin-bottom: 0.8rem;
  box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.param-name  {
  font-family: 'Lora', serif;
  font-size: 1rem;
  font-weight: 600;
  color: #0f172a !important;
}
.param-value {
  font-family: 'Source Code Pro', monospace;
  font-size: 0.88rem;
  color: #475569 !important;
}
.param-range {
  font-family: 'Source Code Pro', monospace;
  font-size: 0.7rem;
  color: #64748b !important;
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 0.2rem 0.75rem;
  border-radius: 20px;
  font-family: 'Source Code Pro', monospace;
  font-size: 0.65rem;
  letter-spacing: 0.08em;
  font-weight: 600;
}
.badge-normal     { background: #f0fdf4; color: #15803d !important; border: 1px solid #86efac; }
.badge-high       { background: #fef2f2; color: #b91c1c !important; border: 1px solid #fca5a5; }
.badge-low        { background: #eff6ff; color: #1d4ed8 !important; border: 1px solid #93c5fd; }
.badge-borderline { background: #fffbeb; color: #92400e !important; border: 1px solid #fcd34d; }
.detail-label {
  font-family: 'Source Code Pro', monospace;
  font-size: 0.6rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #64748b !important;
}
.detail-text {
  font-size: 0.88rem;
  color: #1e293b !important;
  line-height: 1.55;
}
.answer-box {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-top: 3px solid var(--teal);
  border-radius: 10px;
  padding: 1.4rem;
  font-size: 0.93rem;
  line-height: 1.75;
  color: #1e293b !important;
}
.empty-state {
  text-align: center;
  padding: 3.5rem;
  color: #94a3b8 !important;
  font-family: 'Source Code Pro', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.1em;
}
</style>
""", unsafe_allow_html=True)

    # Model status
    model_exists = MODEL_DIR.exists()
    if model_exists:
        meta_path = MODEL_DIR / "training_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            st.markdown(f"""
<div class="model-info">
  ✔ <b>Model ready</b><br>
  Base: {meta.get('base_model','').split('/')[-1]}<br>
  Dataset: {meta.get('dataset','')} · {meta.get('train_size',0):,} examples<br>
  Epochs: {meta.get('epochs','')}
</div>""", unsafe_allow_html=True)
        else:
            st.success("✔ Model found in medscan_model/")

        if not st.session_state.model_loaded:
            if st.button("🔄 Load Model into Memory"):
                with st.spinner("Loading model (~30 seconds)…"):
                    try:
                        m, t = load_model(str(MODEL_DIR))
                        st.session_state.model        = m
                        st.session_state.tokenizer    = t
                        st.session_state.model_loaded = True
                        st.success("Model loaded!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Load error: {e}")
        else:
            st.markdown('<span style="color:#16a34a;font-size:0.85rem">✔ Model active in memory</span>',
                        unsafe_allow_html=True)
    else:
        st.error("medscan_model/ not found.\nRun steps 1 & 2 first.")
        st.code("python 1_prepare_dataset.py\npython 2_finetune.py", language="bash")

    st.markdown("---")
    st.markdown("**Patient Name** *(optional)*")
    st.session_state.patient_name = st.text_input(
        "Patient", value=st.session_state.patient_name,
        placeholder="e.g. Riya Sharma", label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("""
<div style='font-size:0.78rem;color:#64748b;line-height:1.7'>
  <b>Usage</b><br>
  1. Load model (sidebar)<br>
  2. Upload PDF or paste report<br>
  3. Click Analyse<br>
  4. Review the breakdown
</div>""", unsafe_allow_html=True)

    if st.session_state.history:
        st.markdown("---")
        st.markdown(f"**Session history:** {len(st.session_state.history)}")
        if st.button("🗑 Clear"):
            st.session_state.history = []
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='display:flex;align-items:center;gap:14px;padding:1.2rem 0 0.8rem;border-bottom:2px solid #e2e8f0;margin-bottom:1.2rem'>
  <div style='font-size:2.4rem;line-height:1'>🧬</div>
  <div>
    <div class='page-title'>MedScan Local</div>
    <div class='page-sub'>AI Medical Report Analyser · Offline · No API Key Needed</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
  ⚠️ <b>Medical Disclaimer:</b> This is an AI research tool for educational purposes only.
  It does NOT constitute medical advice. Always consult a qualified physician.
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_input, tab_results, tab_history = st.tabs([
    "  📋  Upload Report  ",
    "  🔬  Results  ",
    "  🕘  History  ",
])


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 1 — INPUT
# ═════════════════════════════════════════════════════════════════════════════
with tab_input:
    if not st.session_state.model_loaded:
        st.info("👈 Load the model in the sidebar first before analysing reports.")

    mode = st.radio("Input method", ["Upload PDF", "Paste Text"], horizontal=True,
                    label_visibility="collapsed")
    report_text = ""

    if mode == "Upload PDF":
        st.markdown('<div class="section-label">Upload PDF report</div>', unsafe_allow_html=True)
        f = st.file_uploader("Upload", type=["pdf"], label_visibility="collapsed")
        if f and PDF_OK:
            report_text = extract_pdf_text(f.read())
            if report_text.strip():
                st.success(f"✔ Extracted {len(report_text.split())} words")
                with st.expander("Preview"):
                    st.text(report_text[:1000] + "…")
            else:
                st.warning("Could not extract text — try pasting instead.")
    else:
        st.markdown('<div class="section-label">Paste report text</div>', unsafe_allow_html=True)
        report_text = st.text_area(
            "Report", height=280,
            placeholder="Paste any lab report here:\n\nHaemoglobin: 10.2 g/dL (Normal: 13.5-17.5)\nWBC: 12,500 /μL (Normal: 4,500-11,000)\n...",
            label_visibility="collapsed"
        )

    st.markdown("---")
    col1, col2 = st.columns([1, 3])
    with col1:
        analyse_btn = st.button(
            "🔬 Analyse Report",
            disabled=not (report_text.strip() and st.session_state.model_loaded)
        )
    with col2:
        if not st.session_state.model_loaded:
            st.markdown('<span style="color:#dc2626;font-size:0.82rem">⚠ Load model first</span>',
                        unsafe_allow_html=True)
        elif not report_text.strip():
            st.markdown('<span style="color:#d97706;font-size:0.82rem">Upload or paste a report above</span>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<span style="color:#16a34a;font-size:0.82rem">✔ Ready — {len(report_text.split())} words</span>',
                        unsafe_allow_html=True)

    if analyse_btn:
        with st.spinner("🧬 Analysing report with local model…"):
            result_text = generate_analysis(report_text, st.session_state.patient_name)

        st.session_state.analysis_text = result_text
        st.session_state.history.insert(0, {
            "ts":      datetime.now().strftime("%d %b %Y %H:%M"),
            "patient": st.session_state.patient_name or "Unknown",
            "text":    result_text,
            "report":  report_text[:300],
        })
        st.success("✔ Analysis complete! See the Results tab.")
        st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 2 — RESULTS
# ═════════════════════════════════════════════════════════════════════════════
with tab_results:
    if not st.session_state.analysis_text:
        st.markdown("""
<div class="empty-state">
  <div style='font-size:2.5rem;margin-bottom:0.8rem'>🔬</div>
  NO ANALYSIS YET<br><br>
  Upload a report and click Analyse in the first tab.
</div>""", unsafe_allow_html=True)
    else:
        patient_disp = st.session_state.patient_name or "Patient"
        st.markdown(f"""
<div style='background:linear-gradient(135deg,#0f766e,#0d9488,#14b8a6);
            border-radius:14px;padding:1.2rem 1.6rem;color:#fff;margin-bottom:1.2rem'>
  <div style='font-family:Lora,serif;font-size:1.2rem;font-weight:700;margin-bottom:4px'>
    🧬 Analysis for {patient_disp}
  </div>
  <div style='font-size:0.78rem;opacity:0.8'>Generated by local fine-tuned BioGPT model</div>
</div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-label">Model output</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="answer-box">'
            f'{st.session_state.analysis_text.replace(chr(10),"<br>")}'
            f'</div>',
            unsafe_allow_html=True
        )

        # Download button
        st.download_button(
            "⬇ Download Report",
            data=f"MedScan Analysis — {patient_disp}\n"
                 f"Generated: {datetime.now().strftime('%d %b %Y %H:%M')}\n\n"
                 f"{st.session_state.analysis_text}",
            file_name=f"medscan_{patient_disp.replace(' ','_')}_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
        )

        st.markdown("""
<div style='margin-top:1.2rem;padding:0.8rem 1rem;background:#f8fafc;
            border:1px solid #e2e8f0;border-radius:8px;font-size:0.75rem;color:#94a3b8'>
  ⚠️ This analysis is generated by an AI model trained on biomedical literature.
  It is for informational purposes only. Consult a qualified physician for diagnosis and treatment.
</div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  TAB 3 — HISTORY
# ═════════════════════════════════════════════════════════════════════════════
with tab_history:
    if not st.session_state.history:
        st.markdown("""
<div class="empty-state">
  <div style='font-size:2rem;margin-bottom:0.8rem'>🕘</div>
  NO HISTORY YET
</div>""", unsafe_allow_html=True)
    else:
        for i, item in enumerate(st.session_state.history):
            col_info, col_btn = st.columns([4, 1])
            with col_info:
                st.markdown(f"""
<div style='background:#fff;border:1px solid #e2e8f0;border-radius:10px;
            padding:0.9rem 1.1rem;margin-bottom:0.5rem'>
  <div style='font-family:Lora,serif;font-weight:700;color:#1a2233'>
    {item.get("patient","Unknown")}
  </div>
  <div style='font-family:Source Code Pro,monospace;font-size:0.62rem;
              color:#94a3b8;margin:2px 0 6px'>{item.get("ts","")}</div>
  <div style='font-size:0.8rem;color:#64748b'>{item.get("report","")[:120]}…</div>
</div>""", unsafe_allow_html=True)
            with col_btn:
                if st.button("Load", key=f"h_{i}"):
                    st.session_state.analysis_text = item["text"]
                    st.session_state.patient_name  = item["patient"]
                    st.rerun()
