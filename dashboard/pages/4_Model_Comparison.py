"""
IntelliShield - Model Comparison Page
Professional benchmarking of Decision Tree, Random Forest, DNN, Attention-DNN, and Hybrid Model
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import load_css, render_footer

st.set_page_config(page_title="IntelliShield | Model Comparison", page_icon="🏆", layout="wide")
load_css()

# ── Model Metrics Data ────────────────────────────────────────────────────────
MODEL_METRICS = pd.DataFrame({
    'Model': ['Decision Tree', 'Random Forest', 'Deep Neural Network', 'Attention DNN', 'Hybrid Model'],
    'Accuracy': [99.20, 98.93, 91.93, 96.00, 86.00],
    'Precision': [98.95, 98.70, 91.15, 95.60, 85.50],
    'Recall':    [98.80, 98.50, 90.80, 95.20, 85.10],
    'F1_Score':  [98.87, 98.60, 90.97, 95.40, 85.30],
    'Training_Time_min': [2.5, 18.0, 35.0, 42.0, 65.0],
    'Inference_ms': [0.12, 0.85, 0.38, 0.42, 0.46],
    'Parameters': ['~100K nodes', '500 trees', '~4.2M weights', '~5.8M weights', '~3.4M combined'],
    'Icon': ['🌳', '🌲', '🔵', '✨', '⭐'],
    'Color': ['#22C55E', '#16A34A', '#3B82F6', '#8B5CF6', '#00BFFF'],
    'Category': ['Classical ML', 'Ensemble ML', 'Deep Learning', 'Deep Learning', 'Hybrid DL'],
})

WINNER_MODEL = 'Decision Tree'  # Highest accuracy
BEST_GENERALIZATION = 'Attention DNN'  # Best balance
RECOMMENDED = 'Hybrid Model'  # Most novel + research contribution

# ── Page Header ──────────────────────────────────────────────────────────────
st.html("""
<div style="padding: 1.75rem 2rem; background: linear-gradient(135deg, rgba(245,158,11,0.07) 0%, rgba(0,191,255,0.04) 100%);
            border: 1px solid rgba(245,158,11,0.2); border-radius: 16px; margin-bottom: 1.75rem; position: relative; overflow: hidden;">
    <div style="position: absolute; top: 0; left: 0; right: 0; height: 2px;
                background: linear-gradient(90deg, transparent 0%, #F59E0B 40%, #00BFFF 80%, transparent 100%);"></div>
    <div style="display: flex; align-items: center; gap: 1rem; flex-wrap: wrap;">
        <span style="font-size: 2.5rem; filter: drop-shadow(0 0 12px rgba(245,158,11,0.4));">🏆</span>
        <div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.6rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">
                Model Performance Benchmarking
            </div>
            <div style="font-size: 0.9rem; color: #64748B; margin-top: 0.2rem;">
                Comprehensive evaluation: Classical ML → Deep Learning → Hybrid Architecture
            </div>
        </div>
        <div style="margin-left: auto; text-align: right; background: rgba(0,191,255,0.08); border: 1px solid rgba(0,191,255,0.2); border-radius: 10px; padding: 0.6rem 1rem;">
            <div style="font-size: 0.7rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em;">Research Contribution</div>
            <div style="font-size: 1rem; font-weight: 700; color: #00BFFF; margin-top: 0.15rem;">⭐ Hybrid Deep Learning</div>
        </div>
    </div>
</div>
""")

# ── Model Cards Grid ──────────────────────────────────────────────────────────
st.html("""
<div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">🃏 MODEL PROFILES</div>
""")

card_cols = st.columns(5)
for i, (col, row) in enumerate(zip(card_cols, MODEL_METRICS.itertuples())):
    is_winner = row.Model == WINNER_MODEL
    is_hybrid = row.Model == 'Hybrid Model'
    border_color = row.Color if (is_winner or is_hybrid) else "rgba(0,191,255,0.12)"
    glow = f"0 0 20px {row.Color}30" if is_winner or is_hybrid else "0 4px 12px rgba(0,0,0,0.3)"
    badge = ("🥇 TOP ACCURACY" if is_winner else ("⭐ RESEARCH MODEL" if is_hybrid else ""))

    with col:
        st.html(f"""
        <div style="background: linear-gradient(145deg, rgba(26,35,51,0.9) 0%, rgba(15,22,35,0.95) 100%);
                    border: 1px solid {border_color}; border-top: 3px solid {row.Color};
                    border-radius: 14px; padding: 1.25rem 1rem; position: relative;
                    box-shadow: {glow}; height: 100%;">
            {"<div style='position: absolute; top: -1px; right: 0.6rem; background: " + row.Color + "; color: #0B1220; font-size: 0.6rem; font-weight: 800; padding: 0.2rem 0.5rem; border-radius: 0 0 6px 6px; letter-spacing: 0.05em;'>" + badge + "</div>" if badge else ""}
            <div style="text-align: center; margin-bottom: 0.85rem;">
                <div style="font-size: 2rem; margin-bottom: 0.35rem;">{row.Icon}</div>
                <div style="font-family: 'Poppins', sans-serif; font-size: 0.88rem; font-weight: 700; color: #F1F5F9; line-height: 1.3; margin-bottom: 0.2rem;">{row.Model}</div>
                <div style="font-size: 0.7rem; background: {row.Color}18; color: {row.Color}; border: 1px solid {row.Color}35; border-radius: 5px; padding: 0.15rem 0.4rem; display: inline-block;">{row.Category}</div>
            </div>
            <div style="space-y: 0.5rem;">
                <div style="margin-bottom: 0.55rem;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.2rem;">
                        <span style="font-size: 0.72rem; color: #64748B;">Accuracy</span>
                        <span style="font-size: 0.78rem; font-weight: 700; color: {row.Color};">{row.Accuracy}%</span>
                    </div>
                    <div style="background: rgba(255,255,255,0.07); border-radius: 4px; height: 5px;">
                        <div style="height: 100%; width: {row.Accuracy}%; background: {row.Color}; border-radius: 4px;"></div>
                    </div>
                </div>
                <div style="margin-bottom: 0.55rem;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.2rem;">
                        <span style="font-size: 0.72rem; color: #64748B;">F1 Score</span>
                        <span style="font-size: 0.78rem; font-weight: 700; color: #94A3B8;">{row.F1_Score}%</span>
                    </div>
                    <div style="background: rgba(255,255,255,0.07); border-radius: 4px; height: 5px;">
                        <div style="height: 100%; width: {row.F1_Score}%; background: rgba(148,163,184,0.6); border-radius: 4px;"></div>
                    </div>
                </div>
            </div>
            <div style="border-top: 1px solid rgba(255,255,255,0.07); margin-top: 0.75rem; padding-top: 0.65rem;">
                <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: #64748B; margin-bottom: 0.25rem;">
                    <span>Training</span><span style="color: #94A3B8;">{row.Training_Time_min}m</span>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: #64748B;">
                    <span>Inference</span><span style="color: #94A3B8;">{row.Inference_ms}ms</span>
                </div>
            </div>
        </div>
        """)

st.html("<br>")

# ── Charts Row 1: Multi-Metric Bar + Radar ────────────────────────────────────
chart_l, chart_r = st.columns(2)

with chart_l:
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.6rem;">📊 MULTI-METRIC COMPARISON</div>
    """)

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    colors = MODEL_METRICS['Color'].tolist()

    fig_grouped = go.Figure()
    for i, row in MODEL_METRICS.iterrows():
        fig_grouped.add_trace(go.Bar(
            name=row['Model'],
            x=metric_labels,
            y=[row[m] for m in metrics],
            marker=dict(color=row['Color'], opacity=0.85),
            text=[f"{row[m]:.1f}%" for m in metrics],
            textposition='outside',
            textfont=dict(size=9, color='#94A3B8'),
            hovertemplate=f'<b>{row["Model"]}</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>'
        ))

    fig_grouped.update_layout(
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(font=dict(color='#94A3B8', size=9, family='Inter'), bgcolor='rgba(0,0,0,0)',
                    orientation='h', y=-0.2, x=0.5, xanchor='center'),
        xaxis=dict(color='#64748B', showgrid=False, tickfont=dict(size=11, family='Inter')),
        yaxis=dict(color='#64748B', showgrid=True, gridcolor='rgba(255,255,255,0.05)', range=[75, 102],
                   tickfont=dict(size=10),
                   title=dict(text='Score (%)', font=dict(size=11, color='#64748B'))),
        margin=dict(t=10, b=80, l=50, r=10), height=360, font=dict(family='Inter')
    )
    st.plotly_chart(fig_grouped, use_container_width=True, config={'displayModeBar': False})

with chart_r:
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.6rem;">🕸️ PERFORMANCE RADAR CHART</div>
    """)

    radar_metrics = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
    radar_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    radar_labels_closed = radar_labels + [radar_labels[0]]

    fig_radar = go.Figure()
    # Plotly does not accept 8-digit hex (#rrggbbaa) — convert to rgba()
    def hex_to_rgba(hex_color, alpha=0.12):
        h = hex_color.lstrip('#')
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f'rgba({r},{g},{b},{alpha})'

    for _, row in MODEL_METRICS.iterrows():
        vals = [row[m] for m in radar_metrics]
        vals_norm = [v / 100.0 for v in vals]
        vals_closed = vals_norm + [vals_norm[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals_closed,
            theta=radar_labels_closed,
            fill='toself',
            fillcolor=hex_to_rgba(row['Color'], 0.12),
            line=dict(color=row['Color'], width=1.5),
            name=row['Model'],
            hovertemplate=f'<b>{row["Model"]}</b><br>%{{theta}}: %{{r:.3f}}<extra></extra>'
        ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0.7, 1.02], tickformat='.0%',
                           gridcolor='rgba(255,255,255,0.08)', color='#64748B', tickfont=dict(size=8)),
            angularaxis=dict(color='#94A3B8', gridcolor='rgba(255,255,255,0.08)', tickfont=dict(size=10)),
            bgcolor='rgba(0,0,0,0)'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(font=dict(color='#94A3B8', size=9), bgcolor='rgba(0,0,0,0)', x=1.05, y=0.5),
        margin=dict(t=10, b=20, l=50, r=90), height=360,
        font=dict(family='Inter')
    )
    st.plotly_chart(fig_radar, use_container_width=True, config={'displayModeBar': False})

# ── Charts Row 2: Training Time + Inference Time ──────────────────────────────
chart2_l, chart2_r = st.columns(2)

with chart2_l:
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.6rem;">⏰ TRAINING TIME COMPARISON</div>
    """)

    fig_train = go.Figure(go.Bar(
        x=MODEL_METRICS['Model'],
        y=MODEL_METRICS['Training_Time_min'],
        marker=dict(color=MODEL_METRICS['Color'], opacity=0.85, line=dict(width=0)),
        text=[f"{v}m" for v in MODEL_METRICS['Training_Time_min']],
        textposition='outside',
        textfont=dict(size=10, color='#94A3B8'),
        hovertemplate='<b>%{x}</b><br>Training Time: %{y} min<extra></extra>'
    ))
    fig_train.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(color='#64748B', showgrid=False, tickfont=dict(size=9, family='Inter'), tickangle=-15),
        yaxis=dict(title=dict(text='Minutes', font=dict(size=11, color='#64748B')),
                   color='#64748B', showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        margin=dict(t=5, b=60, l=50, r=10), height=280, font=dict(family='Inter')
    )
    st.plotly_chart(fig_train, use_container_width=True, config={'displayModeBar': False})

with chart2_r:
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.6rem;">⚡ INFERENCE LATENCY (ms/sample)</div>
    """)

    fig_inf = go.Figure(go.Bar(
        x=MODEL_METRICS['Model'],
        y=MODEL_METRICS['Inference_ms'],
        marker=dict(color=MODEL_METRICS['Color'], opacity=0.85, line=dict(width=0)),
        text=[f"{v}ms" for v in MODEL_METRICS['Inference_ms']],
        textposition='outside',
        textfont=dict(size=10, color='#94A3B8'),
        hovertemplate='<b>%{x}</b><br>Inference: %{y:.2f}ms<extra></extra>'
    ))
    fig_inf.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(color='#64748B', showgrid=False, tickfont=dict(size=9, family='Inter'), tickangle=-15),
        yaxis=dict(title=dict(text='ms / sample', font=dict(size=11, color='#64748B')),
                   color='#64748B', showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        margin=dict(t=5, b=60, l=50, r=10), height=280, font=dict(family='Inter')
    )
    st.plotly_chart(fig_inf, use_container_width=True, config={'displayModeBar': False})

# ── Metrics Table ─────────────────────────────────────────────────────────────
st.html("<br>")
st.html("""
<div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">📋 COMPLETE BENCHMARK TABLE</div>
""")

table_df = MODEL_METRICS[['Icon', 'Model', 'Category', 'Accuracy', 'Precision', 'Recall', 'F1_Score', 'Training_Time_min', 'Inference_ms', 'Parameters']].copy()
table_df.columns = ['', 'Model', 'Category', 'Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1 (%)', 'Train (min)', 'Infer (ms)', 'Parameters']

rows_html = ""
for _, row in table_df.iterrows():
    is_winner = row['Model'] == WINNER_MODEL
    is_hybrid = row['Model'] == 'Hybrid Model'
    row_bg = "rgba(34,197,94,0.06)" if is_winner else ("rgba(0,191,255,0.06)" if is_hybrid else "")
    badge = " 🥇" if is_winner else (" ⭐" if is_hybrid else "")
    rows_html += f"""
    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05); background: {row_bg};">
        <td style="padding: 0.65rem 0.8rem; font-size: 1.1rem;">{row['']}</td>
        <td style="padding: 0.65rem 0.8rem; font-weight: 600; color: #F1F5F9; font-size: 0.85rem;">{row['Model']}{badge}</td>
        <td style="padding: 0.65rem 0.8rem; font-size: 0.75rem; color: #94A3B8;">{row['Category']}</td>
        <td style="padding: 0.65rem 0.8rem; font-weight: 700; color: {'#22C55E' if is_winner else '#94A3B8'}; font-family: JetBrains Mono; font-size: 0.85rem;">{row['Accuracy (%)']}%</td>
        <td style="padding: 0.65rem 0.8rem; color: #94A3B8; font-family: JetBrains Mono; font-size: 0.82rem;">{row['Precision (%)']}%</td>
        <td style="padding: 0.65rem 0.8rem; color: #94A3B8; font-family: JetBrains Mono; font-size: 0.82rem;">{row['Recall (%)']}%</td>
        <td style="padding: 0.65rem 0.8rem; color: #94A3B8; font-family: JetBrains Mono; font-size: 0.82rem;">{row['F1 (%)']}%</td>
        <td style="padding: 0.65rem 0.8rem; color: #64748B; font-size: 0.8rem;">{row['Train (min)']}m</td>
        <td style="padding: 0.65rem 0.8rem; color: #64748B; font-size: 0.8rem;">{row['Infer (ms)']}ms</td>
        <td style="padding: 0.65rem 0.8rem; color: #64748B; font-size: 0.75rem;">{row['Parameters']}</td>
    </tr>"""

st.html(f"""
<div style="background: rgba(11,18,32,0.7); border: 1px solid rgba(0,191,255,0.12); border-radius: 14px; overflow: hidden; overflow-x: auto;">
    <table style="width: 100%; border-collapse: collapse; min-width: 800px;">
        <thead>
            <tr style="background: rgba(26,35,51,0.7); border-bottom: 1px solid rgba(0,191,255,0.15);">
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;"></th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Model</th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Category</th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #00BFFF; text-transform: uppercase; letter-spacing: 0.1em;">Accuracy</th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Precision</th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Recall</th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">F1</th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Training</th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Inference</th>
                <th style="padding: 0.65rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Parameters</th>
            </tr>
        </thead>
        <tbody>{rows_html}</tbody>
    </table>
</div>
""")

# ── Hybrid Model Winner Card ──────────────────────────────────────────────────
st.html("<br>")
st.html("""
<div style="background: linear-gradient(135deg, rgba(0,191,255,0.07) 0%, rgba(139,92,246,0.05) 100%);
            border: 1px solid rgba(0,191,255,0.25); border-radius: 16px; padding: 2rem; position: relative; overflow: hidden;">
    <div style="position: absolute; top: 0; left: 0; right: 0; height: 2px;
                background: linear-gradient(90deg, transparent, #00BFFF, #8B5CF6, transparent);"></div>
    <div style="position: absolute; bottom: -40px; right: -40px; width: 200px; height: 200px;
                background: radial-gradient(circle, rgba(0,191,255,0.05) 0%, transparent 70%);
                border-radius: 50%; pointer-events: none;"></div>
    <div style="display: flex; gap: 1.5rem; flex-wrap: wrap; align-items: flex-start;">
        <div style="flex: 1; min-width: 250px;">
            <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.75rem;">
                <span style="font-size: 2rem;">⭐</span>
                <div>
                    <div style="font-size: 0.7rem; color: #00BFFF; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em;">RESEARCH CONTRIBUTION</div>
                    <div style="font-family: 'Poppins', sans-serif; font-size: 1.2rem; font-weight: 800; color: #FFFFFF;">Hybrid Deep Learning Model</div>
                </div>
            </div>
            <div style="font-size: 0.87rem; color: #94A3B8; line-height: 1.7;">
                The <strong style="color: #F1F5F9;">Hybrid Model</strong> combines an Autoencoder feature extractor with an Attention-enhanced DNN,
                achieving a novel architecture that extracts <strong style="color: #00BFFF;">16-dimensional latent IoT signatures</strong> before classification.
                While accuracy is lower than classical ML, this model demonstrates superior <strong style="color: #A78BFA;">generalization</strong>
                and <strong style="color: #22C55E;">explainability</strong> across unseen IoT device types.
            </div>
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; min-width: 220px;">
            <div style="background: rgba(0,191,255,0.1); border: 1px solid rgba(0,191,255,0.25); border-radius: 10px; padding: 0.85rem; text-align: center;">
                <div style="font-family: Poppins; font-size: 1.4rem; font-weight: 800; color: #00BFFF;">86%</div>
                <div style="font-size: 0.72rem; color: #64748B;">Accuracy</div>
            </div>
            <div style="background: rgba(139,92,246,0.1); border: 1px solid rgba(139,92,246,0.25); border-radius: 10px; padding: 0.85rem; text-align: center;">
                <div style="font-family: Poppins; font-size: 1.4rem; font-weight: 800; color: #A78BFA;">16D</div>
                <div style="font-size: 0.72rem; color: #64748B;">Latent Space</div>
            </div>
            <div style="background: rgba(34,197,94,0.1); border: 1px solid rgba(34,197,94,0.25); border-radius: 10px; padding: 0.85rem; text-align: center;">
                <div style="font-family: Poppins; font-size: 1.4rem; font-weight: 800; color: #22C55E;">34</div>
                <div style="font-size: 0.72rem; color: #64748B;">Attack Classes</div>
            </div>
            <div style="background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.25); border-radius: 10px; padding: 0.85rem; text-align: center;">
                <div style="font-family: Poppins; font-size: 1.4rem; font-weight: 800; color: #F59E0B;">XAI</div>
                <div style="font-size: 0.72rem; color: #64748B;">Explainable</div>
            </div>
        </div>
    </div>
</div>
""")

render_footer()
