import streamlit as st
import torch

from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    AlbertTokenizer,
    AlbertForSequenceClassification,
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

import pandas as pd
import altair as alt
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from collections import Counter
import re
import time

# ========================
# CONFIG
# ========================
MODELS_CONFIG = {
    "DistilBERT": {
        "path": "models/Distilbert",
        "tokenizer_cls": DistilBertTokenizer,
        "model_cls": DistilBertForSequenceClassification,
        "color": "#7C3AED",
        "icon": "⚡",
        "description": "Lightweight & fast — 40% smaller than BERT",
    },
    "DeBERTa": {
        "path": "models/Deberta",
        "tokenizer_cls": AutoTokenizer,
        "model_cls": AutoModelForSequenceClassification,
        "color": "#0EA5E9",
        "icon": "🎯",
        "description": "Disentangled attention — state-of-the-art accuracy",
    },
    "ALBERT": {
        "path": "models/Albert",
        "tokenizer_cls": AlbertTokenizer,
        "model_cls": AlbertForSequenceClassification,
        "color": "#10B981",
        "icon": "🧠",
        "description": "Parameter-efficient — cross-layer sharing",
    },
    "ELECTRA": {
        "path": "models/Electra",
        "tokenizer_cls": AutoTokenizer,
        "model_cls": AutoModelForSequenceClassification,
        "color": "#F59E0B",
        "icon": "⚙️",
        "description": "Replaced token detection — efficient pretraining",
    },
    "RoBERTa": {
        "path": "models/Roberta",
        "tokenizer_cls": AutoTokenizer,
        "model_cls": AutoModelForSequenceClassification,
        "color": "#EF4444",
        "icon": "🔬",
        "description": "Robustly optimized — longer training on more data",
    },
}

LABEL_MAP = {
    0: ("Non-Violent", "Safe, neutral or positive content.", "#22C55E"),
    1: ("Offensive", "Harmful but not gender-based violence.", "#F59E0B"),
    2: ("GBV-Specific", "Contains or promotes gender-based violence.", "#EF4444"),
}

LABEL_ICONS = {0: "✅", 1: "⚠️", 2: "🚨"}

# ========================
# MODEL LOADER
# ========================
@st.cache_resource(show_spinner=False)
def load_model(model_name):
    cfg = MODELS_CONFIG[model_name]
    try:
        tokenizer = cfg["tokenizer_cls"].from_pretrained(cfg["path"], use_fast=False)
        model = cfg["model_cls"].from_pretrained(cfg["path"], output_attentions=True)
        model.eval()
        return tokenizer, model, None
    except Exception as e:
        return None, None, str(e)

# ========================
# PREDICTION
# ========================
def predict(text, tokenizer, model):
    start = time.time()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        attentions = outputs.attentions
    elapsed = (time.time() - start) * 1000
    pred_label = int(probs.argmax())
    confidence = float(probs[pred_label]) * 100
    return pred_label, confidence, probs, attentions, inputs, elapsed

# ========================
# VISUALIZATION HELPERS
# ========================
def make_prob_bar_chart(model_results):
    rows = []
    for mname, res in model_results.items():
        if res["error"]:
            continue
        for i, (lbl, _, _) in LABEL_MAP.items():
            rows.append({
                "Model": mname,
                "Class": lbl,
                "Probability (%)": float(res["probs"][i]) * 100,
                "Color": MODELS_CONFIG[mname]["color"],
            })
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("Model:N", axis=alt.Axis(labelAngle=0, title=None, labelColor="#CBD5E1", labelFontSize=11)),
            y=alt.Y("Probability (%):Q", scale=alt.Scale(domain=[0, 100]), title="Probability (%)",
                    axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E1E3A")),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(
                    domain=list(MODELS_CONFIG.keys()),
                    range=[v["color"] for v in MODELS_CONFIG.values()],
                ),
                legend=alt.Legend(title="Model", labelColor="#CBD5E1", titleColor="#94A3B8"),
            ),
            column=alt.Column("Class:N", title=None,
                              header=alt.Header(labelFontSize=13, labelColor="#E2E8F0")),
            tooltip=["Model", "Class", alt.Tooltip("Probability (%):Q", format=".1f")],
        )
        .properties(width=130, height=260)
        .configure_axis(grid=False)
        .configure_view(stroke=None, fill="#0D0D1F")
    )
    return chart


def make_radar_chart(model_results):
    categories = [LABEL_MAP[i][0] for i in range(3)]
    N = 3
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.set_facecolor("#0D0D1F")
    fig.patch.set_facecolor("#0D0D1F")

    for mname, res in model_results.items():
        if res["error"]:
            continue
        probs_closed = list(res["probs"]) + [res["probs"][0]]
        color = MODELS_CONFIG[mname]["color"]
        ax.plot(angles_closed, probs_closed, "o-", linewidth=2, color=color, label=mname)
        ax.fill(angles_closed, probs_closed, alpha=0.12, color=color)

    ax.set_xticks(angles)
    ax.set_xticklabels(categories, color="#E2E8F0", fontsize=12)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], color="#64748B", fontsize=8)
    ax.set_ylim(0, 1)
    ax.tick_params(colors="#E2E8F0")
    ax.spines["polar"].set_color("#2D2D4E")
    ax.yaxis.grid(color="#2D2D4E")
    ax.xaxis.grid(color="#2D2D4E")
    legend = ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.15), frameon=False)
    for text in legend.get_texts():
        text.set_color("#E2E8F0")
    plt.tight_layout()
    return fig


def make_attention_heatmap(attentions, tokens, model_name):
    last_layer = attentions[-1][0]
    avg_attn = last_layer.mean(dim=0).cpu().numpy()

    cmap = LinearSegmentedColormap.from_list(
        "custom", ["#0D0D1F", "#3B0764", "#7C3AED", "#A78BFA", "#EDE9FE"]
    )
    fig, ax = plt.subplots(figsize=(max(8, len(tokens) * 0.55), max(6, len(tokens) * 0.5)))
    ax.set_facecolor("#0D0D1F")
    fig.patch.set_facecolor("#0D0D1F")

    im = ax.imshow(avg_attn, cmap=cmap, vmin=0, vmax=avg_attn.max())
    ax.set_xticks(np.arange(len(tokens)))
    ax.set_yticks(np.arange(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right", color="#E2E8F0", fontsize=9)
    ax.set_yticklabels(tokens, color="#E2E8F0", fontsize=9)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Attention weight", color="#E2E8F0")
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#E2E8F0")
    ax.set_title(f"Attention heatmap — {model_name}", color="#E2E8F0", fontsize=13, pad=14)
    plt.tight_layout()
    return fig


def make_confidence_timeline(model_results):
    rows = []
    for mname, res in model_results.items():
        if not res["error"]:
            rows.append({
                "Model": mname,
                "Confidence (%)": res["confidence"],
                "Prediction": LABEL_ICONS[res["label"]] + " " + LABEL_MAP[res["label"]][0],
                "Latency (ms)": round(res["latency"], 1),
            })
    df = pd.DataFrame(rows)

    base = (
        alt.Chart(df)
        .encode(
            x=alt.X("Model:N", axis=alt.Axis(labelAngle=0, title=None, labelColor="#CBD5E1")),
            y=alt.Y("Confidence (%):Q", scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E1E3A")),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(
                    domain=[r["Model"] for r in rows],
                    range=[MODELS_CONFIG[r["Model"]]["color"] for r in rows],
                ),
                legend=None,
            ),
            tooltip=["Model", "Prediction", "Confidence (%)", "Latency (ms)"],
        )
        .properties(height=300)
    )

    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
    text = base.mark_text(dy=-8, fontSize=12, color="#E2E8F0").encode(
        text=alt.Text("Confidence (%):Q", format=".1f")
    )

    return (
        alt.layer(bars, text)
        .configure_axis(grid=False)
        .configure_view(stroke=None, fill="#0D0D1F")
    )


def make_latency_chart(model_results):
    rows = [
        {"Model": m, "Latency (ms)": round(r["latency"], 1)}
        for m, r in model_results.items()
        if not r["error"]
    ]
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("Model:N", axis=alt.Axis(labelAngle=0, title=None, labelColor="#CBD5E1")),
            y=alt.Y("Latency (ms):Q", title="Inference time (ms)",
                    axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1E1E3A")),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(
                    domain=[r["Model"] for r in rows],
                    range=[MODELS_CONFIG[r["Model"]]["color"] for r in rows],
                ),
                legend=None,
            ),
            tooltip=["Model", "Latency (ms)"],
        )
        .properties(height=260)
        .configure_axis(grid=False)
        .configure_view(stroke=None, fill="#0D0D1F")
    )
    return chart


def render_token_highlights(tokens, attention_scores, model_name, color_hex):
    html = f"<p style='font-size:12px;color:#94A3B8;margin-bottom:8px;'>{MODELS_CONFIG[model_name]['icon']} <b style='color:#E2E8F0'>{model_name}</b></p>"
    for tok, score in zip(tokens, attention_scores):
        alpha = max(0.05, min(score, 1.0))
        r, g, b = int(color_hex[1:3], 16), int(color_hex[3:5], 16), int(color_hex[5:7], 16)
        html += (
            f"<span style='background:rgba({r},{g},{b},{alpha:.2f});padding:3px 7px;"
            f"border-radius:5px;margin:2px;display:inline-block;font-size:13px;color:white;'>{tok}</span>"
        )
    return html


# ========================
# PAGE SETUP
# ========================
st.set_page_config(
    page_title="GBV Classifier — Model Comparison",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🛡️",
)

st.markdown(
    """
<style>
/* ── Hide Streamlit chrome ── */
#MainMenu { visibility: hidden; }
header[data-testid="stHeader"] { display: none !important; }
footer { visibility: hidden; }
.stDeployButton { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
div[data-testid="stDecoration"] { display: none !important; }
.viewerBadge_container__1QSob { display: none !important; }

/* ── Global base ── */
html, body, .stApp {
    background-color: #080814 !important;
    color: #E2E8F0 !important;
    font-family: 'Segoe UI', sans-serif;
}
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1200px !important;
}
h1, h2, h3, h4 { color: #E2E8F0 !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: #0D0D1F !important;
    border-right: 1px solid #1E1E3A !important;
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem !important;
    padding-left: 1.2rem !important;
    padding-right: 1.2rem !important;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {
    color: #CBD5E1 !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #E2E8F0 !important;
    font-size: 1rem !important;
    margin-bottom: 0.5rem !important;
    margin-top: 1rem !important;
}
section[data-testid="stSidebar"] .stCheckbox label {
    color: #CBD5E1 !important;
    font-size: 0.9rem !important;
}
section[data-testid="stSidebar"] .stRadio label {
    color: #CBD5E1 !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small {
    color: #64748B !important;
}
section[data-testid="stSidebar"] .stAlert {
    background-color: #131325 !important;
    border: 1px solid #2D2D4E !important;
    color: #CBD5E1 !important;
}
section[data-testid="stSidebar"] .stAlert p,
section[data-testid="stSidebar"] .stAlert div {
    color: #CBD5E1 !important;
}
section[data-testid="stSidebar"] hr {
    margin: 0.8rem 0 !important;
    border-color: #1E1E3A !important;
}
section[data-testid="stSidebar"] .stCheckbox {
    margin-bottom: 0.25rem !important;
}

/* ── Selectbox ── */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #131325 !important;
    border: 1px solid #2D2D4E !important;
    color: #E2E8F0 !important;
    border-radius: 8px !important;
}
.stSelectbox svg { fill: #94A3B8 !important; }

/* ── Hero ── */
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(135deg, #A78BFA 0%, #EC4899 55%, #F97316 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
    letter-spacing: -0.5px;
}
.hero-sub {
    text-align: center;
    color: #64748B !important;
    font-size: 1rem;
    margin-bottom: 1.8rem;
}

/* ── Textarea ── */
.stTextArea textarea {
    background-color: #0D0D1F !important;
    color: #E2E8F0 !important;
    border: 1px solid #2D2D4E !important;
    border-radius: 10px !important;
    font-size: 14px !important;
    caret-color: #A78BFA !important;
}
.stTextArea textarea:focus {
    border-color: #7C3AED !important;
    box-shadow: 0 0 0 2px #7C3AED33 !important;
}
.stTextArea textarea::placeholder { color: #3D3D5C !important; }
.stTextArea label { color: #94A3B8 !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #7C3AED, #EC4899) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    width: 100%;
    transition: opacity 0.2s ease, transform 0.1s ease !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: transparent !important;
    border-bottom: 1px solid #1E1E3A !important;
    padding-bottom: 2px;
}
.stTabs [data-baseweb="tab"] {
    background: #0D0D1F !important;
    border: 1px solid #2D2D4E !important;
    border-radius: 8px 8px 0 0 !important;
    color: #64748B !important;
    padding: 8px 16px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    transition: all 0.2s !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #A78BFA !important;
    border-color: #3D2D6E !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7C3AED22, #EC489918) !important;
    border-color: #7C3AED !important;
    color: #C4B5FD !important;
}

/* ── Cards ── */
.verdict-box {
    background: #0D0D1F;
    border-radius: 14px;
    border: 1px solid #2D2D4E;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s;
}
.metric-chip {
    background: #0D0D1F;
    border: 1px solid #2D2D4E;
    border-radius: 10px;
    padding: 10px 14px;
    text-align: center;
}

/* ── DataFrames ── */
.stDataFrame { background: #0D0D1F !important; }
.stDataFrame table { background: #0D0D1F !important; }
.stDataFrame thead th {
    background-color: #131325 !important;
    color: #A78BFA !important;
    border-bottom: 1px solid #2D2D4E !important;
}
.stDataFrame tbody tr:nth-child(even) { background-color: #0D0D1F !important; }
.stDataFrame tbody tr:nth-child(odd)  { background-color: #111122 !important; }
.stDataFrame tbody td { color: #CBD5E1 !important; border-color: #1E1E3A !important; }

/* ── Progress bar ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #7C3AED, #EC4899) !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background-color: #0D0D1F !important;
    border: 1px solid #2D2D4E !important;
    border-radius: 8px !important;
    color: #CBD5E1 !important;
}
.streamlit-expanderContent {
    background-color: #080814 !important;
    border: 1px solid #2D2D4E !important;
    border-top: none !important;
}

/* ── Warning / info boxes ── */
.stWarning {
    background: #1A1205 !important;
    border: 1px solid #F59E0B44 !important;
    border-radius: 8px !important;
    color: #FCD34D !important;
}

/* ── Section headers ── */
.section-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #4B5563 !important;
    margin-bottom: 0.5rem;
    margin-top: 0.2rem;
    padding-left: 2px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ========================
# SIDEBAR
# ========================
with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:10px;margin-bottom:4px;'>"
        "<span style='font-size:1.5rem;'>🛡️</span>"
        "<span style='font-size:1.1rem;font-weight:700;color:#E2E8F0;'>GBV Classifier</span>"
        "</div>"
        "<p style='color:#4B5563;font-size:12px;margin:0 0 0 0;padding:0;'>Applied Data Science Project</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("<p class='section-label'>Select Models</p>", unsafe_allow_html=True)
    selected_models = []
    for mname, cfg in MODELS_CONFIG.items():
        checked = st.checkbox(
            f"{cfg['icon']} {mname}",
            value=True,
            key=f"sel_{mname}",
            help=cfg["description"],
        )
        if checked:
            selected_models.append(mname)

    st.divider()
    st.markdown("<p class='section-label'>Analysis Mode</p>", unsafe_allow_html=True)
    analysis_mode = st.radio(
        "Mode",
        ["Compare All", "Single Model"],
        label_visibility="collapsed",
    )
    if analysis_mode == "Single Model":
        focus_model = st.selectbox(
            "Choose model",
            selected_models if selected_models else list(MODELS_CONFIG.keys()),
        )
    else:
        focus_model = None

    st.divider()
    st.markdown("<p class='section-label'>Label Guide</p>", unsafe_allow_html=True)
    st.markdown(
        "<div style='background:#131325;border:1px solid #2D2D4E;border-radius:8px;padding:10px 12px;'>"
        "<p style='margin:0 0 6px;font-size:13px;color:#CBD5E1;'>✅ <b>Non-Violent</b> — safe content</p>"
        "<p style='margin:0 0 6px;font-size:13px;color:#CBD5E1;'>⚠️ <b>Offensive</b> — harmful, not GBV</p>"
        "<p style='margin:0;font-size:13px;color:#CBD5E1;'>🚨 <b>GBV-Specific</b> — gender-based violence</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='color:#374151;font-size:11px;margin-top:10px;'>For research only. Always verify critical cases with human review.</p>",
        unsafe_allow_html=True,
    )

# ========================
# MAIN
# ========================
st.markdown("<h1 class='hero-title'>Gender-Based Violence Text Classifier</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='hero-sub'>Multi-model comparison powered by transformer architectures</p>",
    unsafe_allow_html=True,
)

user_input = st.text_area(
    "Enter text to analyse",
    height=130,
    placeholder="Paste or type your text here…",
    label_visibility="collapsed",
)

col_btn, col_clear = st.columns([5, 1])
with col_btn:
    run = st.button("🔍  Analyse Text", use_container_width=True)
with col_clear:
    if st.button("✕ Clear", use_container_width=True):
        st.rerun()

if run:
    if not user_input.strip():
        st.warning("Please enter some text first.")
        st.stop()

    if not selected_models:
        st.warning("Select at least one model from the sidebar.")
        st.stop()

    active_models = [focus_model] if focus_model else selected_models
    model_results = {}

    progress = st.progress(0, text="Loading models…")
    for i, mname in enumerate(active_models):
        progress.progress(i / len(active_models), text=f"Running {mname}…")
        tokenizer, mdl, err = load_model(mname)
        if err:
            model_results[mname] = {"error": err}
        else:
            label, conf, probs, attn, inputs, latency = predict(user_input, tokenizer, mdl)
            token_ids = inputs["input_ids"][0]
            tokens = tokenizer.convert_ids_to_tokens(token_ids)
            last_attn = attn[-1][0].mean(dim=0).mean(dim=0).detach().numpy()
            last_attn_norm = (last_attn - last_attn.min()) / (last_attn.max() - last_attn.min() + 1e-6)
            model_results[mname] = {
                "error": None,
                "label": label,
                "confidence": conf,
                "probs": probs,
                "tokens": tokens,
                "attention": last_attn_norm,
                "full_attentions": attn,
                "latency": latency,
            }
    progress.progress(1.0, text="Done!")
    time.sleep(0.3)
    progress.empty()

    # ── Summary cards ──────────────────────────────────────────────
    st.markdown(
        "<p class='section-label' style='margin-top:1.5rem;'>Results overview</p>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(active_models))
    for col, mname in zip(cols, active_models):
        res = model_results[mname]
        with col:
            if res["error"]:
                st.markdown(
                    f"<div class='verdict-box'>"
                    f"<b style='color:#EF4444'>{MODELS_CONFIG[mname]['icon']} {mname}</b>"
                    f"<p style='color:#EF4444;font-size:12px;margin-top:6px;'>Error: {res['error']}</p></div>",
                    unsafe_allow_html=True,
                )
            else:
                lbl_text, _, lbl_color = LABEL_MAP[res["label"]]
                icon = LABEL_ICONS[res["label"]]
                mcolor = MODELS_CONFIG[mname]["color"]
                st.markdown(
                    f"""
<div class='verdict-box' style='border-color:{mcolor}55;'>
  <p style='font-size:12px;color:#64748B;margin:0 0 8px;'>{MODELS_CONFIG[mname]['icon']} <b style='color:{mcolor};'>{mname}</b></p>
  <p style='font-size:1.35rem;font-weight:700;color:#E2E8F0;margin:0 0 6px;'>{icon} {lbl_text}</p>
  <p style='font-size:1.8rem;font-weight:800;color:{mcolor};margin:0 0 10px;line-height:1;'>{res['confidence']:.1f}<span style='font-size:1rem;font-weight:500;'>%</span></p>
  <div style='height:5px;background:#1E1E3A;border-radius:4px;overflow:hidden;'>
    <div style='height:100%;width:{res["confidence"]}%;background:linear-gradient(90deg,{mcolor}99,{mcolor});border-radius:4px;transition:width 0.6s ease;'></div>
  </div>
  <p style='font-size:11px;color:#374151;margin:8px 0 0;'>{res["latency"]:.0f} ms inference</p>
</div>
""",
                    unsafe_allow_html=True,
                )

    # ── Tabs ──────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Probability comparison",
        "🎯 Confidence & latency",
        "🌐 Radar chart",
        "🔥 Word importance",
        "🧬 Attention heatmaps",
    ])

    with tab1:
        st.markdown(
            "<p class='section-label' style='margin-top:0.8rem;'>Class probability breakdown — all models</p>",
            unsafe_allow_html=True,
        )
        valid = {k: v for k, v in model_results.items() if not v["error"]}
        if valid:
            st.altair_chart(make_prob_bar_chart(valid), use_container_width=True)

        st.markdown(
            "<p class='section-label' style='margin-top:1.2rem;'>Probability table</p>",
            unsafe_allow_html=True,
        )
        rows = []
        for mname, res in model_results.items():
            if not res["error"]:
                rows.append({
                    "Model": f"{MODELS_CONFIG[mname]['icon']} {mname}",
                    "✅ Non-Violent": f"{res['probs'][0]*100:.1f}%",
                    "⚠️ Offensive": f"{res['probs'][1]*100:.1f}%",
                    "🚨 GBV-Specific": f"{res['probs'][2]*100:.1f}%",
                    "Verdict": LABEL_ICONS[res["label"]] + " " + LABEL_MAP[res["label"]][0],
                })
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                "<p class='section-label' style='margin-top:0.8rem;'>Confidence per model</p>",
                unsafe_allow_html=True,
            )
            st.altair_chart(make_confidence_timeline(model_results), use_container_width=True)
        with c2:
            st.markdown(
                "<p class='section-label' style='margin-top:0.8rem;'>Inference latency (ms)</p>",
                unsafe_allow_html=True,
            )
            st.altair_chart(make_latency_chart(model_results), use_container_width=True)

    with tab3:
        st.markdown(
            "<p class='section-label' style='margin-top:0.8rem;'>Probability distribution radar</p>",
            unsafe_allow_html=True,
        )
        valid = {k: v for k, v in model_results.items() if not v["error"]}
        if valid:
            fig = make_radar_chart(valid)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with tab4:
        st.markdown(
            "<p class='section-label' style='margin-top:0.8rem;'>Token importance — attention-weighted highlights</p>",
            unsafe_allow_html=True,
        )
        st.caption("Stronger colour = higher model attention on that token.")
        for mname, res in model_results.items():
            if res["error"]:
                continue
            html = render_token_highlights(
                res["tokens"], res["attention"], mname, MODELS_CONFIG[mname]["color"]
            )
            st.markdown(
                f"<div style='background:#0D0D1F;border:1px solid #2D2D4E;border-radius:10px;"
                f"padding:14px 16px;margin-bottom:14px;line-height:2.4;'>{html}</div>",
                unsafe_allow_html=True,
            )

    with tab5:
        st.markdown(
            "<p class='section-label' style='margin-top:0.8rem;'>Full attention heatmaps</p>",
            unsafe_allow_html=True,
        )
        for mname, res in model_results.items():
            if res["error"]:
                continue
            with st.expander(
                f"{MODELS_CONFIG[mname]['icon']} {mname} attention heatmap", expanded=False
            ):
                fig = make_attention_heatmap(res["full_attentions"], res["tokens"], mname)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

    # ── Ensemble vote ──────────────────────────────────────────────
    valid_labels = [v["label"] for v in model_results.values() if not v["error"]]
    if len(valid_labels) > 1:
        st.divider()
        st.markdown(
            "<p class='section-label'>Ensemble verdict</p>",
            unsafe_allow_html=True,
        )
        vote_counts = Counter(valid_labels)
        majority = vote_counts.most_common(1)[0][0]
        maj_lbl, _, maj_color = LABEL_MAP[majority]
        avg_conf = np.mean([v["confidence"] for v in model_results.values() if not v["error"]])
        agreement = vote_counts[majority] / len(valid_labels) * 100

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"<div class='metric-chip'>"
                f"<p style='color:#64748B;font-size:11px;font-weight:600;letter-spacing:1px;text-transform:uppercase;margin:0 0 6px;'>Majority verdict</p>"
                f"<p style='font-size:1.25rem;font-weight:700;color:{maj_color};margin:0;'>"
                f"{LABEL_ICONS[majority]} {maj_lbl}</p></div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"<div class='metric-chip'>"
                f"<p style='color:#64748B;font-size:11px;font-weight:600;letter-spacing:1px;text-transform:uppercase;margin:0 0 6px;'>Avg confidence</p>"
                f"<p style='font-size:1.25rem;font-weight:700;color:#A78BFA;margin:0;'>{avg_conf:.1f}%</p></div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"<div class='metric-chip'>"
                f"<p style='color:#64748B;font-size:11px;font-weight:600;letter-spacing:1px;text-transform:uppercase;margin:0 0 6px;'>Model agreement</p>"
                f"<p style='font-size:1.25rem;font-weight:700;color:#10B981;margin:0;'>{agreement:.0f}%</p></div>",
                unsafe_allow_html=True,
            )