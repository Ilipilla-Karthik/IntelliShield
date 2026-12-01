"""
IntelliShield - Analytics Page
Interactive Plotly SOC Analytics Dashboard with threat analysis, feature statistics, and temporal monitoring.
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
from utils import load_css, render_footer, load_sample_dataset, run_hybrid_prediction, FEATURE_COLUMNS

st.set_page_config(page_title="IntelliShield | Analytics", page_icon="📊", layout="wide")
load_css()

# ── Page Header ──────────────────────────────────────────────────────────────
st.html("""
<div style="padding: 1.75rem 2rem; background: linear-gradient(135deg, rgba(139,92,246,0.07) 0%, rgba(0,191,255,0.04) 100%);
            border: 1px solid rgba(139,92,246,0.2); border-radius: 16px; margin-bottom: 1.75rem; position: relative; overflow: hidden;">
    <div style="position: absolute; top: 0; left: 0; right: 0; height: 2px;
                background: linear-gradient(90deg, transparent 0%, #8B5CF6 40%, #00BFFF 70%, transparent 100%);"></div>
    <div style="display: flex; align-items: center; gap: 1rem;">
        <span style="font-size: 2.5rem; filter: drop-shadow(0 0 12px rgba(139,92,246,0.4));">📊</span>
        <div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.6rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">
                Threat Analytics Dashboard
            </div>
            <div style="font-size: 0.9rem; color: #64748B; margin-top: 0.2rem;">
                Interactive SOC intelligence — Attack profiling, traffic analysis, confidence analytics
            </div>
        </div>
    </div>
</div>
""")

# ── Filters Row ───────────────────────────────────────────────────────────────
with st.expander("🔧 Dashboard Filters", expanded=False):
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        severity_filter = st.multiselect(
            "Threat Severity",
            ["CRITICAL", "HIGH", "MEDIUM", "LOW", "SAFE", "NORMAL"],
            default=["CRITICAL", "HIGH", "MEDIUM", "LOW", "SAFE", "NORMAL"]
        )
    with fc2:
        num_records = st.slider("Sample Size for Analysis", 50, 500, 200, 50)
    with fc3:
        top_n = st.slider("Top N Attack Types to Show", 5, 20, 10)

# ── Load Analytics Dataset ────────────────────────────────────────────────────
@st.cache_data(show_spinner="Running prediction pipeline for analytics...")
def get_analytics_data(n: int):
    df = load_sample_dataset(n)
    result = run_hybrid_prediction(df)
    if result:
        return result['results_df'], result['summary'], result['raw_predictions'], df
    return None, None, None, None

with st.spinner("⚡ Loading analytics intelligence..."):
    results_df, summary, raw_preds, raw_df = get_analytics_data(num_records)

if results_df is None:
    st.error("Failed to load prediction data for analytics.")
    st.stop()

# Filter results by selected severity
filtered_df = results_df[results_df['Threat_Level'].isin(severity_filter)] if severity_filter else results_df

# ─── KPI Strip ───────────────────────────────────────────────────────────────
st.html("""
<div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">📡 SESSION INTELLIGENCE SNAPSHOT</div>
""")

k1, k2, k3, k4, k5, k6 = st.columns(6)
kpis = [
    (k1, summary['total_records'], "Records", "#00BFFF", "📦"),
    (k2, summary['critical_count'], "Critical", "#EF4444", "🚨"),
    (k3, summary['threat_count'], "Threats", "#F59E0B", "⚔️"),
    (k4, summary['benign_count'], "Benign", "#22C55E", "✅"),
    (k5, f"{summary['avg_confidence']:.1f}%", "Avg Confidence", "#8B5CF6", "🎯"),
    (k6, f"{summary['avg_latency_per_sample_ms']:.2f}ms", "Inference Latency", "#06B6D4", "⏱️"),
]
for col, val, label, color, icon in kpis:
    with col:
        st.html(f"""
        <div style="background: rgba(26,35,51,0.7); border: 1px solid {color}20; border-top: 2px solid {color};
                    border-radius: 10px; padding: 0.9rem 0.6rem; text-align: center;">
            <div style="font-size: 1.1rem;">{icon}</div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.35rem; font-weight: 800; color: {color}; line-height: 1.2;">{val}</div>
            <div style="font-size: 0.72rem; color: #64748B; margin-top: 0.2rem; font-weight: 500;">{label}</div>
        </div>
        """)

st.html("<br>")

# ─── ROW 1: Attack Distribution + Threat Severity ─────────────────────────────
st.html("""
<div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">⚔️ ATTACK INTELLIGENCE</div>
""")

row1_l, row1_r = st.columns([1.4, 1])

with row1_l:
    atk_counts = filtered_df['Predicted_Attack'].value_counts().head(top_n)
    color_map = {
        'BenignTraffic': '#22C55E',
    }
    bar_colors = []
    for atk in atk_counts.index:
        atk_l = atk.lower()
        if 'benign' in atk_l:
            bar_colors.append('#22C55E')
        elif any(t in atk_l for t in ['ddos', 'dos', 'flood', 'mirai']):
            bar_colors.append('#EF4444')
        elif any(t in atk_l for t in ['recon', 'scan', 'discovery', 'ping']):
            bar_colors.append('#F59E0B')
        else:
            bar_colors.append('#8B5CF6')

    fig_atk = go.Figure(go.Bar(
        y=atk_counts.index,
        x=atk_counts.values,
        orientation='h',
        marker=dict(color=bar_colors, opacity=0.85, line=dict(width=0)),
        text=[f"  {v}" for v in atk_counts.values],
        textposition='outside',
        textfont=dict(color='#94A3B8', size=10, family='JetBrains Mono'),
        hovertemplate='<b>%{y}</b><br>Count: %{x}<extra></extra>'
    ))
    fig_atk.update_layout(
        title=dict(text=f'Top {top_n} Attack Distributions', font=dict(color='#94A3B8', size=13, family='Poppins'), x=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', color='#64748B',
                   tickfont=dict(size=10, family='JetBrains Mono')),
        yaxis=dict(showgrid=False, color='#94A3B8',
                   tickfont=dict(size=10, family='JetBrains Mono'), autorange='reversed'),
        margin=dict(t=35, b=5, l=10, r=50), height=380,
        font=dict(family='Inter')
    )
    st.plotly_chart(fig_atk, use_container_width=True, config={'displayModeBar': False})

with row1_r:
    sev_counts = filtered_df['Threat_Level'].value_counts()
    sev_colors_map = {'CRITICAL': '#EF4444', 'HIGH': '#F97316', 'MEDIUM': '#EAB308', 'LOW': '#3B82F6', 'SAFE': '#22C55E', 'NORMAL': '#22C55E'}
    sev_colors_list = [sev_colors_map.get(s, '#00BFFF') for s in sev_counts.index]

    fig_sev = go.Figure(go.Pie(
        labels=sev_counts.index,
        values=sev_counts.values,
        hole=0.52,
        marker=dict(colors=sev_colors_list, line=dict(color='#0B1220', width=2)),
        textinfo='label+percent',
        textfont=dict(color='#F1F5F9', size=10, family='Inter'),
        hovertemplate='<b>%{label}</b><br>%{value} events (%{percent})<extra></extra>',
        insidetextorientation='radial'
    ))
    fig_sev.update_layout(
        title=dict(text='Threat Severity Breakdown', font=dict(color='#94A3B8', size=13, family='Poppins'), x=0.05),
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        margin=dict(t=35, b=10, l=20, r=20), height=380,
        annotations=[dict(text='Severity', x=0.5, y=0.5,
                         font=dict(size=11, color='#64748B', family='Poppins'), showarrow=False)]
    )
    st.plotly_chart(fig_sev, use_container_width=True, config={'displayModeBar': False})

# ─── ROW 2: Confidence Histogram + Traffic Class Scatter ─────────────────────
row2_l, row2_r = st.columns(2)

with row2_l:
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.6rem;">🎯 CONFIDENCE SCORE DISTRIBUTION</div>
    """)

    threat_df = filtered_df[filtered_df['Predicted_Attack'] != 'BenignTraffic']
    benign_df = filtered_df[filtered_df['Predicted_Attack'] == 'BenignTraffic']

    fig_conf = go.Figure()
    if len(threat_df):
        fig_conf.add_trace(go.Histogram(
            x=threat_df['Confidence'] * 100, nbinsx=20, name='Threats',
            marker=dict(color='rgba(239,68,68,0.6)', line=dict(color='#EF4444', width=0.5)),
            hovertemplate='Confidence: %{x:.1f}%<br>Count: %{y}<extra>Threats</extra>'
        ))
    if len(benign_df):
        fig_conf.add_trace(go.Histogram(
            x=benign_df['Confidence'] * 100, nbinsx=20, name='Benign',
            marker=dict(color='rgba(34,197,94,0.5)', line=dict(color='#22C55E', width=0.5)),
            hovertemplate='Confidence: %{x:.1f}%<br>Count: %{y}<extra>Benign</extra>'
        ))

    fig_conf.update_layout(
        barmode='overlay',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(font=dict(color='#94A3B8', size=10), bgcolor='rgba(0,0,0,0)'),
        xaxis=dict(title=dict(text='Confidence (%)', font=dict(size=11, color='#64748B')),
                   color='#64748B', showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title=dict(text='Count', font=dict(size=11, color='#64748B')),
                   color='#64748B', showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        margin=dict(t=5, b=30, l=40, r=10), height=300,
        font=dict(family='Inter')
    )
    st.plotly_chart(fig_conf, use_container_width=True, config={'displayModeBar': False})

with row2_r:
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.6rem;">📡 ATTACK CLASS CONFIDENCE MAP</div>
    """)

    top_atks = filtered_df['Predicted_Attack'].value_counts().head(8).index.tolist()
    scatter_data = filtered_df[filtered_df['Predicted_Attack'].isin(top_atks)].copy()

    color_list_scatter = ['#EF4444', '#F59E0B', '#8B5CF6', '#00BFFF', '#22C55E', '#EC4899', '#F97316', '#06B6D4']
    fig_scatter = go.Figure()
    for i, atk in enumerate(top_atks):
        atk_rows = scatter_data[scatter_data['Predicted_Attack'] == atk]
        fig_scatter.add_trace(go.Box(
            y=atk_rows['Confidence'] * 100,
            name=atk[:20],
            marker=dict(color=color_list_scatter[i % len(color_list_scatter)]),
            line=dict(color=color_list_scatter[i % len(color_list_scatter)]),
            boxpoints='outliers',
            hovertemplate=f'<b>{atk}</b><br>Confidence: %{{y:.1f}}%<extra></extra>'
        ))
    fig_scatter.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        xaxis=dict(color='#64748B', showgrid=False, tickfont=dict(size=8, family='JetBrains Mono'),
                   tickangle=-25),
        yaxis=dict(title=dict(text='Confidence (%)', font=dict(size=11, color='#64748B')),
                   color='#64748B', showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        margin=dict(t=5, b=80, l=40, r=10), height=300,
        font=dict(family='Inter')
    )
    st.plotly_chart(fig_scatter, use_container_width=True, config={'displayModeBar': False})

# ─── ROW 3: Feature Statistics ────────────────────────────────────────────────
st.html("<br>")
st.html("""
<div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">🔬 NETWORK FEATURE ANALYSIS</div>
""")

feat_l, feat_r = st.columns(2)

with feat_l:
    # Feature importance based on variance (proxy for discriminative power)
    numeric_raw = raw_df.select_dtypes(include=[np.number])
    feat_vars = numeric_raw.var().sort_values(ascending=False).head(15)
    feat_vars_norm = feat_vars / feat_vars.max()

    fig_feat = go.Figure(go.Bar(
        x=feat_vars_norm.values.tolist(),
        y=feat_vars_norm.index.tolist(),
        orientation='h',
        marker=dict(
            color=feat_vars_norm.values.tolist(),
            colorscale=[[0, '#1A2333'], [0.4, '#8B5CF6'], [1.0, '#00BFFF']],
            showscale=False
        ),
        hovertemplate='<b>%{y}</b><br>Normalized Variance: %{x:.4f}<extra></extra>',
        text=[f"{v:.3f}" for v in feat_vars_norm.values],
        textposition='outside',
        textfont=dict(color='#64748B', size=9, family='JetBrains Mono'),
    ))
    fig_feat.update_layout(
        title=dict(text='Top 15 Features by Variance (Discriminative Power)', font=dict(color='#94A3B8', size=12, family='Poppins'), x=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', color='#64748B', tickfont=dict(size=9)),
        yaxis=dict(showgrid=False, color='#94A3B8', tickfont=dict(size=9, family='JetBrains Mono'), autorange='reversed'),
        margin=dict(t=35, b=5, l=10, r=55), height=380, font=dict(family='Inter')
    )
    st.plotly_chart(fig_feat, use_container_width=True, config={'displayModeBar': False})

with feat_r:
    # Correlation heatmap (top 10 features)
    top_feat_cols = feat_vars.head(10).index.tolist()
    available_cols = [c for c in top_feat_cols if c in raw_df.columns]

    if available_cols and len(available_cols) >= 3:
        corr_matrix = raw_df[available_cols].corr().round(3)
        fig_corr = go.Figure(go.Heatmap(
            z=corr_matrix.values,
            x=[c[:12] for c in corr_matrix.columns],
            y=[c[:12] for c in corr_matrix.index],
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values.round(2),
            texttemplate='%{text:.1f}',
            textfont=dict(size=8),
            hovertemplate='%{y} ↔ %{x}<br>Correlation: %{z:.3f}<extra></extra>'
        ))
        fig_corr.update_layout(
            title=dict(text='Feature Correlation Matrix (Top 10)', font=dict(color='#94A3B8', size=12, family='Poppins'), x=0),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(color='#64748B', tickfont=dict(size=8, family='JetBrains Mono'), tickangle=-30),
            yaxis=dict(color='#64748B', tickfont=dict(size=8, family='JetBrains Mono')),
            margin=dict(t=35, b=70, l=10, r=10), height=380
        )
        st.plotly_chart(fig_corr, use_container_width=True, config={'displayModeBar': False})

# ─── ROW 4: Simulated Real-Time Network Traffic ───────────────────────────────
st.html("<br>")
st.html("""
<div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
            text-transform: uppercase; margin-bottom: 0.75rem;">📈 SIMULATED REAL-TIME NETWORK TRAFFIC MONITOR</div>
""")

# Generate synthetic time-series traffic data
np.random.seed(42)
time_points = pd.date_range(start='2026-07-24 22:00', periods=60, freq='1min')
normal_traffic = 800 + np.random.normal(0, 60, 60) + np.sin(np.arange(60) * 0.3) * 120
anomaly_traffic = np.zeros(60)
attack_mask = np.zeros(60, dtype=bool)
# Inject attack spikes
for spike in [15, 16, 17, 35, 36, 50, 51, 52]:
    anomaly_traffic[spike] = np.random.uniform(2500, 5000)
    attack_mask[spike] = True

fig_traffic = go.Figure()
fig_traffic.add_trace(go.Scatter(
    x=time_points, y=normal_traffic, mode='lines',
    name='Normal Traffic', fill='tozeroy',
    line=dict(color='#00BFFF', width=1.5),
    fillcolor='rgba(0,191,255,0.08)',
    hovertemplate='Time: %{x}<br>Packets/s: %{y:.0f}<extra>Normal</extra>'
))
fig_traffic.add_trace(go.Scatter(
    x=time_points[attack_mask], y=anomaly_traffic[attack_mask],
    mode='markers', name='Attack Spike',
    marker=dict(color='#EF4444', size=12, symbol='x', line=dict(width=2, color='#EF4444')),
    hovertemplate='⚠️ Attack Spike<br>Time: %{x}<br>Packets/s: %{y:.0f}<extra>ATTACK</extra>'
))
fig_traffic.add_hline(
    y=1500, line_dash="dash", line_color="#F59E0B", line_width=1.5,
    annotation_text="Alert Threshold", annotation_font_color="#F59E0B",
    annotation_font_size=10
)
fig_traffic.update_layout(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    legend=dict(font=dict(color='#94A3B8', size=10), bgcolor='rgba(0,0,0,0)', orientation='h', y=-0.15),
    xaxis=dict(color='#64748B', showgrid=True, gridcolor='rgba(255,255,255,0.04)', tickfont=dict(size=9)),
    yaxis=dict(title=dict(text='Packets / sec', font=dict(size=11, color='#64748B')),
               color='#64748B', showgrid=True, gridcolor='rgba(255,255,255,0.04)'),
    margin=dict(t=10, b=40, l=60, r=20), height=280,
    font=dict(family='Inter')
)
st.plotly_chart(fig_traffic, use_container_width=True, config={'displayModeBar': False})

render_footer()
