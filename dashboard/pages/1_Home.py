"""
IntelliShield - Home Page
Hero dashboard with live metrics, quick stats, project pipeline, and threat overview.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import textwrap
import sys
import os
import random
import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import load_css, render_footer

st.set_page_config(
    page_title="IntelliShield | Home",
    page_icon="🏠",
    layout="wide"
)
load_css()

# ─── HERO SECTION ────────────────────────────────────────────────────────────
st.html("""
<div style="position: relative; padding: 3rem 2rem 2.5rem; background: linear-gradient(135deg,
    rgba(0,191,255,0.06) 0%, rgba(139,92,246,0.04) 50%, transparent 100%);
    border: 1px solid rgba(0,191,255,0.12); border-radius: 20px; margin-bottom: 2rem;
    overflow: hidden;">

    
    <div style="position: absolute; top: -50px; right: -50px; width: 250px; height: 250px;
                background: radial-gradient(circle, rgba(0,191,255,0.08) 0%, transparent 70%);
                border-radius: 50%; pointer-events: none;"></div>
    <div style="position: absolute; bottom: -30px; left: 30%; width: 180px; height: 180px;
                background: radial-gradient(circle, rgba(139,92,246,0.06) 0%, transparent 70%);
                border-radius: 50%; pointer-events: none;"></div>

    
    <div style="position: relative; z-index: 1; display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 1.5rem;">
        <div>
            <div style="display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.75rem;">
                <span style="font-size: 2.8rem; filter: drop-shadow(0 0 16px rgba(0,191,255,0.5));">🛡️</span>
                <div>
                    <div style="font-family: 'Poppins', sans-serif; font-size: 2.5rem; font-weight: 800;
                                background: linear-gradient(135deg, #FFFFFF 25%, #00BFFF 60%, #8B5CF6 100%);
                                -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                                letter-spacing: -0.03em; line-height: 1.0;">IntelliShield</div>
                    <div style="font-size: 0.95rem; color: #64748B; font-weight: 400; margin-top: 0.15rem;">
                        Explainable Hybrid Deep Learning Framework for IoT Intrusion Detection
                    </div>
                </div>
            </div>
            <div style="display: flex; gap: 0.75rem; flex-wrap: wrap; margin-top: 1rem;">
                <div style="display: flex; align-items: center; gap: 0.4rem; background: rgba(34,197,94,0.1);
                            border: 1px solid rgba(34,197,94,0.3); border-radius: 20px; padding: 0.35rem 0.9rem;">
                    <div style="width: 7px; height: 7px; background: #22C55E; border-radius: 50%;
                                box-shadow: 0 0 8px rgba(34,197,94,0.8);"></div>
                    <span style="font-size: 0.8rem; font-weight: 700; color: #22C55E; letter-spacing: 0.05em;">SYSTEM ACTIVE</span>
                </div>
                <div style="background: rgba(0,191,255,0.1); border: 1px solid rgba(0,191,255,0.25);
                            border-radius: 20px; padding: 0.35rem 0.9rem;">
                    <span style="font-size: 0.8rem; font-weight: 600; color: #00BFFF;">⚡ Real-Time Detection</span>
                </div>
                <div style="background: rgba(139,92,246,0.1); border: 1px solid rgba(139,92,246,0.25);
                            border-radius: 20px; padding: 0.35rem 0.9rem;">
                    <span style="font-size: 0.8rem; font-weight: 600; color: #A78BFA;">🔍 XAI Enabled</span>
                </div>
            </div>
        </div>
        <div style="text-align: right; padding: 1rem 1.25rem; background: rgba(11,18,32,0.5);
                    border: 1px solid rgba(0,191,255,0.15); border-radius: 12px; min-width: 200px;">
            <div style="font-size: 0.72rem; color: #475569; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em;">SOC NODE STATUS</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: #22C55E; font-family: 'JetBrains Mono', monospace; margin: 0.35rem 0;">ONLINE</div>
            <div style="font-size: 0.78rem; color: #64748B; font-family: 'JetBrains Mono', monospace;">
                Engine v2.4 · TF 2.21
            </div>
        </div>
    </div>
</div>
""")

# ─── QUICK STATS ROW ─────────────────────────────────────────────────────────
st.html("""
<div style="font-size: 0.72rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">
    📊 DATASET INTELLIGENCE OVERVIEW
</div>
""")

c1, c2, c3, c4, c5 = st.columns(5)

stat_data = [
    (c1, "5.49M", "Total Records", "Network flow samples from IoT devices", "📦", "#00BFFF"),
    (c2, "46", "Feature Dimensions", "Rich network telemetry attributes", "🔬", "#8B5CF6"),
    (c3, "34", "Attack Classes", "Unique IoT threat categories", "⚔️", "#EF4444"),
    (c4, "5", "AI Models", "From DT to Hybrid Deep Learning", "🧠", "#22C55E"),
    (c5, "99.2%", "Peak Accuracy", "Decision Tree on CIC IoT 2023", "🎯", "#F59E0B"),
]

for col, val, label, sub, icon, color in stat_data:
    with col:
        st.html(f"""
        <div style="background: linear-gradient(145deg, rgba(26,35,51,0.85) 0%, rgba(15,22,35,0.9) 100%);
                    border: 1px solid rgba(0,191,255,0.12); border-radius: 14px; padding: 1.25rem 1rem;
                    text-align: center; transition: all 0.3s ease; cursor: default;
                    box-shadow: 0 4px 20px rgba(0,0,0,0.3); height: 100%;">
            <div style="font-size: 1.75rem; margin-bottom: 0.5rem;">{icon}</div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.8rem; font-weight: 800;
                        color: {color}; line-height: 1.1;">{val}</div>
            <div style="font-size: 0.82rem; font-weight: 700; color: #F1F5F9; margin: 0.35rem 0 0.25rem 0;">{label}</div>
            <div style="font-size: 0.72rem; color: #64748B; line-height: 1.4;">{sub}</div>
        </div>
        """)

st.html("<br>")

# ─── CORE CAPABILITY CARDS ───────────────────────────────────────────────────
st.html("""
<div style="font-size: 0.72rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">
    🔥 CORE CAPABILITIES
</div>
""")

cap1, cap2, cap3 = st.columns(3)

capabilities = [
    (cap1, "🧠", "Hybrid Deep Learning", "#00BFFF",
     "Autoencoder + Attention DNN", 
     "Dual-stage neural architecture: Autoencoder extracts 16-dim latent IoT network signatures, then a custom Attention DNN classifies all 34 threat categories with exceptional precision.",
     ["Latent Space: 16 dims", "Autoencoder + DNN", "34-Class Output"]),
    (cap2, "⚡", "Real-Time Threat Detection", "#22C55E",
     "Sub-millisecond Inference",
     "Stream-based prediction engine processes live IoT network flows with < 0.5ms per-sample latency. Built for SOC environments and edge deployment scenarios.",
     ["Avg. Latency: ~0.4ms", "Batch + Stream", "CSV + Live API"]),
    (cap3, "🔍", "XAI Explainability", "#A78BFA",
     "LIME / Feature Attribution",
     "Every threat classification includes granular explainability: which network features (flow rate, flags, packet stats) most influenced the prediction, enabling analyst confidence.",
     ["Feature Attribution", "Confidence Scores", "Top-3 Candidates"]),
]

for col, icon, title, color, tag, desc, chips in capabilities:
    chips_html = "".join([f'<span style="background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.1); border-radius: 5px; padding: 0.2rem 0.55rem; font-size: 0.73rem; color: #94A3B8; white-space: nowrap;">{c}</span>' for c in chips])
    with col:
        st.html(f"""
        <div style="background: linear-gradient(145deg, rgba(26,35,51,0.8) 0%, rgba(18,26,42,0.9) 100%);
                    border: 1px solid rgba(0,191,255,0.12); border-radius: 16px; padding: 1.75rem 1.5rem;
                    position: relative; overflow: hidden; height: 100%;">
            <div style="position: absolute; top: 0; left: 0; right: 0; height: 2px;
                        background: linear-gradient(90deg, transparent, {color}, transparent); opacity: 0.7;"></div>
            <div style="font-size: 2.2rem; margin-bottom: 0.75rem;">{icon}</div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.1rem; font-weight: 700; color: #FFFFFF; margin-bottom: 0.25rem;">{title}</div>
            <div style="font-size: 0.75rem; font-weight: 600; color: {color}; margin-bottom: 0.85rem;">{tag}</div>
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.65; margin-bottom: 1rem;">{desc}</div>
            <div style="display: flex; gap: 0.4rem; flex-wrap: wrap;">{chips_html}</div>
        </div>
        """)

st.html("<br>")

# ─── PROJECT PIPELINE TIMELINE ───────────────────────────────────────────────
st.html("""
<div style="font-size: 0.72rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">
    🗺️ PROJECT RESEARCH PIPELINE
</div>
""")

pipeline_stages = [
    ("01", "📊", "EDA", "Exploratory Data Analysis of 5.49M IoT flow records across 34 attack classes"),
    ("02", "🔧", "Preprocessing", "Feature engineering, normalization, SMOTE balancing, label encoding"),
    ("03", "🌳", "ML Baselines", "Decision Tree & Random Forest benchmarking (99.2% / 98.9%)"),
    ("04", "🧪", "Deep Learning", "DNN (91.9%) & Attention-DNN (96%) architectures evaluated"),
    ("05", "🤖", "Autoencoder", "Feature extraction: 46 raw dims → 16-dim latent IoT signatures"),
    ("06", "⭐", "Hybrid Model", "Autoencoder + Attention DNN unified — best generalization"),
    ("07", "🔍", "Explainability", "LIME-based feature attribution, confidence scores, XAI audit trails"),
    ("08", "🚀", "Deployment", "Streamlit SOC Dashboard — production-ready threat intelligence UI"),
]

cols = st.columns(len(pipeline_stages))
for i, (col, (num, icon, title, desc)) in enumerate(zip(cols, pipeline_stages)):
    with col:
        is_current = (i == len(pipeline_stages) - 1)
        border_color = "#00BFFF" if is_current else "rgba(0,191,255,0.15)"
        bg = "rgba(0,191,255,0.08)" if is_current else "rgba(26,35,51,0.6)"
        st.html(f"""
        <div style="background: {bg}; border: 1px solid {border_color}; border-radius: 10px;
                    padding: 1rem 0.65rem; text-align: center; position: relative;">
            <div style="width: 24px; height: 24px; background: {'#00BFFF' if is_current else 'rgba(0,191,255,0.3)'};
                        color: {'#0B1220' if is_current else '#F1F5F9'}; border-radius: 50%;
                        font-size: 0.7rem; font-weight: 700; display: flex; align-items: center;
                        justify-content: center; margin: 0 auto 0.5rem auto;">{num}</div>
            <div style="font-size: 1.3rem; margin-bottom: 0.3rem;">{icon}</div>
            <div style="font-size: 0.8rem; font-weight: 700; color: {'#00BFFF' if is_current else '#F1F5F9'}; margin-bottom: 0.3rem;">{title}</div>
            <div style="font-size: 0.68rem; color: #64748B; line-height: 1.4;">{desc}</div>
            {'<div style="position: absolute; top: 0.5rem; right: 0.4rem; width: 6px; height: 6px; background: #00BFFF; border-radius: 50%; box-shadow: 0 0 6px rgba(0,191,255,0.8);"></div>' if is_current else ''}
        </div>
        """)

st.html("<br>")

# ─── LIVE THREAT FEED + MINI CHART ───────────────────────────────────────────
left_col, right_col = st.columns([1.2, 1])

with left_col:
    st.html("""
    <div style="font-size: 0.72rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.75rem;">
        📡 SIMULATED REAL-TIME THREAT FEED
    </div>
    """)

    events = [
        ("CRITICAL", "#EF4444", "DDoS-SYN_Flood", "192.168.1.47", "22:41:03"),
        ("CRITICAL", "#EF4444", "Mirai-greeth_flood", "10.0.0.128", "22:40:57"),
        ("MEDIUM",   "#F59E0B", "Recon-PortScan", "172.16.0.55", "22:40:51"),
        ("CRITICAL", "#EF4444", "MITM-ArpSpoofing", "192.168.1.12", "22:40:44"),
        ("BENIGN",   "#22C55E", "BenignTraffic", "10.0.0.5", "22:40:39"),
        ("MEDIUM",   "#F59E0B", "Recon-OSScan", "192.168.0.200", "22:40:31"),
        ("CRITICAL", "#EF4444", "DDoS-UDP_Flood", "10.0.1.77", "22:40:25"),
        ("BENIGN",   "#22C55E", "BenignTraffic", "10.0.0.9", "22:40:18"),
    ]

    st.html("""
    <div style="background: rgba(11,18,32,0.7); border: 1px solid rgba(0,191,255,0.15); border-radius: 14px; overflow: hidden;">
        <div style="display: grid; grid-template-columns: 90px 1fr 120px 90px; gap: 0;
                    padding: 0.6rem 1rem; border-bottom: 1px solid rgba(0,191,255,0.1);
                    background: rgba(26,35,51,0.5);">
            <span style="font-size: 0.7rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">SEVERITY</span>
            <span style="font-size: 0.7rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">ATTACK TYPE</span>
            <span style="font-size: 0.7rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">SOURCE IP</span>
            <span style="font-size: 0.7rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em; text-align: right;">TIME</span>
        </div>
    """)

    for sev, color, atk, ip, ts in events:
        st.html(f"""
        <div style="display: grid; grid-template-columns: 90px 1fr 120px 90px; gap: 0;
                    padding: 0.65rem 1rem; border-bottom: 1px solid rgba(255,255,255,0.04);
                    transition: background 0.2s;">
            <span style="font-size: 0.73rem; font-weight: 700; color: {color};
                         background: {color}18; border: 1px solid {color}35;
                         border-radius: 5px; padding: 0.15rem 0.45rem; width: fit-content;">{sev}</span>
            <span style="font-size: 0.82rem; color: #F1F5F9; font-weight: 500; font-family: 'JetBrains Mono', monospace;">{atk}</span>
            <span style="font-size: 0.78rem; color: #64748B; font-family: 'JetBrains Mono', monospace;">{ip}</span>
            <span style="font-size: 0.75rem; color: #475569; font-family: 'JetBrains Mono', monospace; text-align: right;">{ts}</span>
        </div>
        """)

    st.markdown(textwrap.dedent("</div>"), unsafe_allow_html=True)

with right_col:
    st.html("""
    <div style="font-size: 0.72rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.75rem;">
        📈 THREAT LEVEL DISTRIBUTION
    </div>
    """)

    # Donut Chart - Threat Categories
    labels = ["DDoS Attacks", "Recon", "Malware/Exploit", "Benign", "DoS", "Mirai Botnet"]
    values = [38.2, 12.4, 9.6, 21.0, 10.3, 8.5]
    colors = ["#EF4444", "#F59E0B", "#8B5CF6", "#22C55E", "#F97316", "#EC4899"]

    fig_donut = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color='#0B1220', width=2)),
        textinfo='percent',
        textfont=dict(color='#F1F5F9', size=11, family='Inter'),
        hovertemplate='<b>%{label}</b><br>%{value}% of traffic<extra></extra>'
    ))

    fig_donut.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        legend=dict(
            font=dict(color='#94A3B8', size=10, family='Inter'),
            bgcolor='rgba(0,0,0,0)',
            x=0.78, y=0.5,
            xanchor='left', yanchor='middle',
        ),
        margin=dict(t=10, b=10, l=0, r=80),
        height=280,
        annotations=[dict(
            text='IoT Traffic',
            x=0.38, y=0.5,
            font=dict(size=12, color='#94A3B8', family='Poppins'),
            showarrow=False
        )]
    )

    st.plotly_chart(fig_donut, use_container_width=True, config={'displayModeBar': False})

    # Mini threat tally
    tally_items = [
        ("🔴", "Critical", "47 events", "#EF4444"),
        ("🟡", "Medium", "23 events", "#F59E0B"),
        ("🟢", "Benign", "131 events", "#22C55E"),
    ]
    cols_t = st.columns(3)
    for c, (dot, lvl, cnt, color) in zip(cols_t, tally_items):
        with c:
            st.html(f"""
            <div style="text-align: center; padding: 0.5rem; background: rgba(26,35,51,0.6);
                        border: 1px solid {color}25; border-radius: 8px;">
                <div style="font-size: 0.9rem;">{dot}</div>
                <div style="font-size: 0.72rem; color: {color}; font-weight: 700;">{lvl}</div>
                <div style="font-size: 0.8rem; color: #F1F5F9; font-weight: 600;">{cnt}</div>
            </div>
            """)

st.html("<br>")

# ─── MODEL ACCURACY BANNER ───────────────────────────────────────────────────
st.html("""
<div style="font-size: 0.72rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">
    🏆 MODEL PERFORMANCE AT A GLANCE
</div>
""")

models_perf = [
    ("🌳", "Decision Tree", 99.2, "#22C55E"),
    ("🌲", "Random Forest", 98.9, "#16A34A"),
    ("🔵", "Deep Neural Net", 91.9, "#3B82F6"),
    ("✨", "Attention DNN", 96.0, "#8B5CF6"),
    ("⭐", "Hybrid Model", 86.0, "#00BFFF"),
]

m_cols = st.columns(len(models_perf))
for col, (icon, name, acc, color) in zip(m_cols, models_perf):
    with col:
        st.html(f"""
        <div style="background: rgba(26,35,51,0.7); border: 1px solid rgba(0,191,255,0.12);
                    border-radius: 12px; padding: 1.1rem 0.75rem; text-align: center;">
            <div style="font-size: 1.5rem; margin-bottom: 0.4rem;">{icon}</div>
            <div style="font-size: 0.78rem; font-weight: 600; color: #94A3B8; margin-bottom: 0.5rem; line-height: 1.3;">{name}</div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.5rem; font-weight: 800; color: {color};">{acc}%</div>
            <div style="background: rgba(255,255,255,0.07); border-radius: 4px; height: 5px; margin-top: 0.6rem; overflow: hidden;">
                <div style="height: 100%; width: {acc}%; background: linear-gradient(90deg, {color}80, {color}); border-radius: 4px; transition: width 0.8s ease;"></div>
            </div>
        </div>
        """)

render_footer()
