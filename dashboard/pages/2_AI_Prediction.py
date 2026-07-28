"""
IntelliShield - AI Prediction Page
Upload CSV → Run Hybrid DL Pipeline → Display Threat Cards & Analytics
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import time
import io
import textwrap
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    load_css, render_footer, load_all_models, load_sample_dataset,
    run_hybrid_prediction, classify_threat_severity, FEATURE_COLUMNS
)

st.set_page_config(page_title="IntelliShield | AI Prediction", page_icon="🤖", layout="wide")
load_css()

# ── Page Header ──────────────────────────────────────────────────────────────
st.html("""
<div style="padding: 1.75rem 2rem; background: linear-gradient(135deg, rgba(0,191,255,0.07) 0%, rgba(139,92,246,0.04) 100%);
            border: 1px solid rgba(0,191,255,0.15); border-radius: 16px; margin-bottom: 1.75rem; position: relative; overflow: hidden;">
    <div style="position: absolute; top: 0; left: 0; right: 0; height: 2px;
                background: linear-gradient(90deg, transparent 0%, #00BFFF 40%, #8B5CF6 70%, transparent 100%);"></div>
    <div style="display: flex; align-items: center; gap: 1rem;">
        <span style="font-size: 2.5rem; filter: drop-shadow(0 0 12px rgba(0,191,255,0.4));">🤖</span>
        <div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.6rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">
                AI Threat Prediction Engine
            </div>
            <div style="font-size: 0.9rem; color: #64748B; margin-top: 0.2rem;">
                Upload IoT network telemetry CSV → Hybrid DL Pipeline → Real-Time Threat Classification
            </div>
        </div>
    </div>
</div>
""")

# ── Upload + Sample ───────────────────────────────────────────────────────────
left_col, right_col = st.columns([1.4, 1])

with left_col:
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.6rem;">📂 UPLOAD NETWORK TELEMETRY</div>
    """)

    uploaded_file = st.file_uploader(
        "Drag & drop a CSV file containing 46 IoT network features",
        type=['csv'],
        help="CSV must contain the 46 standard IoT-23 / CIC-IoT 2023 network flow features",
        label_visibility="collapsed"
    )

    st.html("""
    <div style="text-align: center; color: #475569; font-size: 0.82rem; margin: 0.6rem 0;">— or —</div>
    """)

    col_sample, col_rows = st.columns([2, 1])
    with col_rows:
        num_sample = st.selectbox("Rows", [25, 50, 100, 250, 500], index=4, label_visibility="visible")
    with col_sample:
        load_sample = st.button("⚡ Load Sample Test Data", use_container_width=True)

with right_col:
    st.html("""
    <div style="background: rgba(11,18,32,0.7); border: 1px solid rgba(0,191,255,0.12); border-radius: 14px; padding: 1.25rem 1.5rem; height: 100%;">
        <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 1rem;">
            ⚙️ PREDICTION PIPELINE
        </div>
    """)

    steps = [
        ("1", "MinMax Scaler", "Normalizes 46 features to [0,1]", "#00BFFF"),
        ("2", "Autoencoder", "46 dims → 16 latent features", "#8B5CF6"),
        ("3", "Hybrid Model", "Attention DNN → 34-class softmax", "#F59E0B"),
        ("4", "Label Decode", "Integer → attack class name", "#22C55E"),
    ]
    for step_num, step_name, step_desc, color in steps:
        st.html(f"""
        <div style="display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.65rem;">
            <div style="width: 26px; height: 26px; background: {color}22; border: 1px solid {color}55;
                        border-radius: 50%; display: flex; align-items: center; justify-content: center;
                        flex-shrink: 0; font-size: 0.75rem; font-weight: 700; color: {color};">{step_num}</div>
            <div>
                <div style="font-size: 0.85rem; font-weight: 600; color: #F1F5F9;">{step_name}</div>
                <div style="font-size: 0.75rem; color: #64748B;">{step_desc}</div>
            </div>
        </div>
        """)

    st.markdown(textwrap.dedent("</div>"), unsafe_allow_html=True)

# ── Load DataFrame from upload or sample — persisted via session_state ───────
# Streamlit reruns the entire script on every widget interaction (button clicks
# included), so we store the DataFrame in st.session_state to survive reruns.

if load_sample:
    with st.spinner(f"Loading {num_sample} sample records from CIC-IoT 2023 test set..."):
        st.session_state['input_df'] = load_sample_dataset(num_sample)
        st.session_state['input_source'] = f"Sample — {num_sample} rows from CIC-IoT 2023 test set"
    st.success(f"✅ Loaded {len(st.session_state['input_df']):,} records from test dataset.")

elif uploaded_file is not None:
    try:
        df_uploaded = pd.read_csv(uploaded_file)
        st.session_state['input_df'] = df_uploaded
        st.session_state['input_source'] = f"{uploaded_file.name} — {len(df_uploaded):,} rows × {len(df_uploaded.columns)} columns"
        st.success(f"✅ File uploaded: **{uploaded_file.name}** — {len(df_uploaded):,} rows × {len(df_uploaded.columns)} columns")
    except Exception as e:
        st.error(f"❌ Error reading CSV: {e}")

# Retrieve from session state (survives Predict button rerun)
input_df = st.session_state.get('input_df', None)

# Show status banner when data is already loaded (from a previous action)
if input_df is not None and not load_sample and uploaded_file is None:
    st.info(f"📂 Data loaded: {st.session_state.get('input_source', f'{len(input_df):,} rows')} — ready for prediction.")

# ── Data Preview ──────────────────────────────────────────────────────────────
if input_df is not None:
    st.html("<br>")
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin-bottom: 0.6rem;">👁️ DATA PREVIEW & FEATURE VALIDATION</div>
    """)

    tab_data, tab_stats = st.tabs(["📋 Raw Records", "📊 Feature Statistics"])

    with tab_data:
        st.dataframe(
            input_df.head(20).style.set_properties(**{
                'background-color': 'rgba(26,35,51,0.5)',
                'color': '#F1F5F9',
                'border': '1px solid rgba(0,191,255,0.1)',
                'font-size': '12px',
                'font-family': 'JetBrains Mono, monospace'
            }),
            use_container_width=True,
            height=280
        )

    with tab_stats:
        # Feature validation
        present = [f for f in FEATURE_COLUMNS if f in input_df.columns]
        missing = [f for f in FEATURE_COLUMNS if f not in input_df.columns]

        mc1, mc2 = st.columns(2)
        with mc1:
            st.metric("Features Present", f"{len(present)} / 46",
                     delta=f"{len(missing)} missing" if missing else "All features available",
                     delta_color="inverse" if missing else "normal")
        with mc2:
            numeric_df = input_df.select_dtypes(include=[np.number])
            st.metric("Numeric Columns", len(numeric_df.columns),
                     delta=f"{len(input_df.columns) - len(numeric_df.columns)} non-numeric")

        if missing:
            st.warning(f"⚠️ Missing features (will be zero-filled): `{'`, `'.join(missing[:10])}`{'...' if len(missing) > 10 else ''}")

        stats_df = input_df[present[:15]].describe().T.round(4)
        st.dataframe(stats_df.style.background_gradient(cmap='Blues', axis=0),
                     use_container_width=True)

    # ── Predict Button ────────────────────────────────────────────────────────
    st.html("<br>")
    predict_clicked = st.button(
        "🚀 Run Hybrid AI Prediction Engine",
        use_container_width=True,
        type="primary"
    )

    if predict_clicked:
        st.html("<br>")

        # Animated multi-stage progress
        progress_bar = st.progress(0)
        status_text = st.empty()

        stages = [
            (15, "🔧 Applying MinMax Scaler to 46 features..."),
            (35, "🧠 Encoding through Autoencoder (46→16 latent dims)..."),
            (70, "⚡ Running Hybrid Attention-DNN (34-class classification)..."),
            (90, "🔍 Decoding predictions via Label Encoder..."),
            (100, "✅ Generating Threat Intelligence Report..."),
        ]
        for pct, msg in stages:
            status_text.markdown(f"""
            <div style="padding: 0.6rem 1rem; background: rgba(0,191,255,0.08); border: 1px solid rgba(0,191,255,0.2);
                        border-radius: 8px; font-size: 0.87rem; color: #00BFFF; font-weight: 500;">{msg}</div>
            """, unsafe_allow_html=True)
            progress_bar.progress(pct)
            time.sleep(0.35)

        status_text.empty()
        progress_bar.empty()

        # Run actual prediction
        with st.spinner("Computing predictions..."):
            result = run_hybrid_prediction(input_df)

        if result:
            summary = result['summary']
            results_df = result['results_df']
            raw_preds = result['raw_predictions']

            # ── Summary Metrics Row ───────────────────────────────────────────
            st.html("""
            <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                        text-transform: uppercase; margin: 1.25rem 0 0.75rem 0;">
                📊 PREDICTION SUMMARY
            </div>
            """)

            sm1, sm2, sm3, sm4, sm5 = st.columns(5)
            summary_cards = [
                (sm1, "📦", str(summary['total_records']), "Records Analyzed", "#00BFFF"),
                (sm2, "🚨", str(summary['critical_count']), "Critical Threats", "#EF4444"),
                (sm3, "✅", str(summary['benign_count']), "Benign Traffic", "#22C55E"),
                (sm4, "🎯", f"{summary['avg_confidence']:.1f}%", "Avg. Confidence", "#8B5CF6"),
                (sm5, "⏱️", f"{summary['avg_latency_per_sample_ms']:.2f}ms", "Avg. Latency / Record", "#F59E0B"),
            ]
            for col, icon, val, label, color in summary_cards:
                with col:
                    st.html(f"""
                    <div style="background: linear-gradient(145deg, rgba(26,35,51,0.85) 0%, rgba(15,22,35,0.9) 100%);
                                border: 1px solid {color}25; border-radius: 12px; padding: 1rem 0.75rem;
                                text-align: center; position: relative; overflow: hidden;">
                        <div style="position: absolute; top: 0; left: 0; right: 0; height: 2px;
                                    background: {color};"></div>
                        <div style="font-size: 1.5rem; margin-bottom: 0.3rem;">{icon}</div>
                        <div style="font-family: 'Poppins', sans-serif; font-size: 1.6rem; font-weight: 800;
                                    color: {color};">{val}</div>
                        <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 0.2rem;">{label}</div>
                    </div>
                    """)

            # ── Top Detected Threats ──────────────────────────────────────────
            top_threat_name = summary['top_threat']
            if top_threat_name != "None (Traffic Clean)":
                top_threat_rows = results_df[results_df['Predicted_Attack'] == top_threat_name]
                top_conf = top_threat_rows['Confidence'].max() if not top_threat_rows.empty else 0.95
                res = classify_threat_severity(top_threat_name, top_conf)
            else:
                res = classify_threat_severity("BenignTraffic", 1.0)

            if len(res) == 5:
                threat_sev, threat_color, threat_badge, threat_msg, threat_icon = res
            else:
                threat_sev, threat_color, threat_badge, threat_msg = res
                threat_icon = "🚨" if threat_sev == "CRITICAL" else ("⚠️" if threat_sev == "HIGH" else "⚡")

            st.html(f"""
            <div style="margin: 1.5rem 0 0.75rem 0; padding: 1.25rem 1.5rem;
                        background: {threat_color}10; border: 1px solid {threat_color}35;
                        border-left: 4px solid {threat_color}; border-radius: 12px;">
                <div style="display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap;">
                    <span style="font-size: 1.6rem;">{threat_icon}</span>
                    <div>
                        <div style="font-size: 0.72rem; font-weight: 700; color: {threat_color}; text-transform: uppercase; letter-spacing: 0.1em;">Primary Threat Status ({threat_sev})</div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.05rem; font-weight: 700; color: #F1F5F9; margin-top: 0.2rem;">{top_threat_name}</div>
                    </div>
                    <div style="margin-left: auto; text-align: right;">
                        <div style="font-size: 0.82rem; color: #F1F5F9; font-weight: 500;">{threat_msg}</div>
                    </div>
                </div>
            </div>
            """)

            # ── Detailed Result Cards + Charts ────────────────────────────────
            st.html("""
            <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                        text-transform: uppercase; margin: 1.25rem 0 0.75rem 0;">
                🃏 THREAT CLASSIFICATION CARDS (TOP 12)
            </div>
            """)

            display_results = results_df.head(12)
            card_cols = st.columns(3)

            for idx, row in display_results.iterrows():
                col_idx = idx % 3
                with card_cols[col_idx]:
                    sev_color = row['Severity_Color']
                    conf_pct = row['Confidence'] * 100
                    sev_level = row['Threat_Level']
                    icon = row.get('Icon', '🛡️')
                    msg = row.get('Message', row['Recommendation'])
                    
                    st.html(f"""
                    <div style="background: rgba(26,35,51,0.85); border: 1px solid {sev_color}35;
                                border-left: 4px solid {sev_color}; border-radius: 12px; padding: 1rem 1.15rem;
                                margin-bottom: 0.85rem; box-shadow: 0 4px 16px rgba(0,0,0,0.25);">
                        <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.65rem;">
                            <div style="display: flex; align-items: center; gap: 0.55rem;">
                                <span style="font-size: 1.25rem;">{icon}</span>
                                <div>
                                    <div style="font-size: 0.68rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em;">Record #{row['Record_ID']}</div>
                                    <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; font-weight: 700; color: #F1F5F9; margin-top: 0.1rem; line-height: 1.3;">{row['Predicted_Attack']}</div>
                                </div>
                            </div>
                            <span style="font-size: 0.72rem; font-weight: 700; color: {sev_color}; background: {sev_color}18;
                                         border: 1px solid {sev_color}40; border-radius: 6px; padding: 0.2rem 0.55rem; white-space: nowrap; flex-shrink: 0; letter-spacing: 0.04em;">{sev_level}</span>
                        </div>
                        <div style="margin-bottom: 0.6rem;">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;">
                                <span style="font-size: 0.72rem; color: #64748B; font-weight: 500;">Confidence</span>
                                <span style="font-size: 0.8rem; font-weight: 700; color: {sev_color}; font-family: 'JetBrains Mono', monospace;">{conf_pct:.1f}%</span>
                            </div>
                            <div style="background: rgba(255,255,255,0.08); border-radius: 4px; height: 6px; overflow: hidden;">
                                <div style="height: 100%; width: {min(conf_pct, 100)}%; background: linear-gradient(90deg, {sev_color}90, {sev_color}); border-radius: 4px;"></div>
                            </div>
                        </div>
                        <div style="font-size: 0.76rem; color: #94A3B8; line-height: 1.45; font-weight: 400;">{msg}</div>
                    </div>
                    """)

            # ── Charts Row ────────────────────────────────────────────────────
            st.html("<br>")
            chart_l, chart_r = st.columns(2)

            with chart_l:
                st.html("""
                <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                            text-transform: uppercase; margin-bottom: 0.6rem;">
                    📊 ATTACK DISTRIBUTION
                </div>
                """)
                atk_counts = results_df['Predicted_Attack'].value_counts().head(10)
                fig_bar = go.Figure(go.Bar(
                    x=atk_counts.values,
                    y=atk_counts.index,
                    orientation='h',
                    marker=dict(
                        color=atk_counts.values,
                        colorscale=[[0, '#1A2333'], [0.5, '#00BFFF'], [1.0, '#EF4444']],
                        line=dict(color='rgba(0,0,0,0)', width=0)
                    ),
                    text=atk_counts.values,
                    textposition='outside',
                    textfont=dict(color='#94A3B8', size=11),
                    hovertemplate='<b>%{y}</b><br>Count: %{x}<extra></extra>'
                ))
                fig_bar.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', color='#64748B', tickfont=dict(size=10)),
                    yaxis=dict(showgrid=False, color='#94A3B8', tickfont=dict(size=10, family='JetBrains Mono')),
                    margin=dict(t=5, b=5, l=10, r=40), height=320,
                    font=dict(family='Inter', color='#94A3B8')
                )
                st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})

            with chart_r:
                st.html("""
                <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                            text-transform: uppercase; margin-bottom: 0.6rem;">
                    🎯 CONFIDENCE DISTRIBUTION
                </div>
                """)
                fig_hist = go.Figure(go.Histogram(
                    x=results_df['Confidence'] * 100,
                    nbinsx=20,
                    marker=dict(
                        color='#00BFFF',
                        opacity=0.8,
                        line=dict(color='rgba(0,0,0,0)')
                    ),
                    hovertemplate='Confidence: %{x:.1f}%<br>Count: %{y}<extra></extra>'
                ))
                fig_hist.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(title=dict(text='Confidence (%)', font=dict(color='#64748B', size=11)),
                               showgrid=True, gridcolor='rgba(255,255,255,0.05)', color='#64748B'),
                    yaxis=dict(title=dict(text='Count', font=dict(color='#64748B', size=11)),
                               showgrid=True, gridcolor='rgba(255,255,255,0.05)', color='#64748B'),
                    margin=dict(t=5, b=30, l=40, r=10), height=320,
                    font=dict(family='Inter', color='#94A3B8')
                )
                st.plotly_chart(fig_hist, use_container_width=True, config={'displayModeBar': False})

            # ── Top 3 Candidates per Threat ────────────────────────────────
            if len(results_df) > 0:
                st.html("""
                <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                            text-transform: uppercase; margin: 1rem 0 0.75rem 0;">
                    🔍 TOP-3 CANDIDATE CLASSES (FIRST 5 RECORDS)
                </div>
                """)

                sample5 = results_df.head(5)
                rows_html = ""
                for _, row in sample5.iterrows():
                    rows_html += f"""
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                        <td style="padding: 0.6rem 0.8rem; font-family: JetBrains Mono; font-size: 0.78rem; color: #94A3B8;">#{row['Record_ID']}</td>
                        <td style="padding: 0.6rem 0.8rem; font-family: JetBrains Mono; font-size: 0.8rem; color: #F1F5F9; font-weight: 600;">{row['Predicted_Attack']}</td>
                        <td style="padding: 0.6rem 0.8rem; color: #22C55E; font-size: 0.8rem; font-weight: 600;">{row['Top_Class_1']} ({row['Top_Prob_1']*100:.1f}%)</td>
                        <td style="padding: 0.6rem 0.8rem; color: #F59E0B; font-size: 0.78rem;">{row['Top_Class_2']} ({row['Top_Prob_2']*100:.1f}%)</td>
                        <td style="padding: 0.6rem 0.8rem; color: #8B5CF6; font-size: 0.78rem;">{row['Top_Class_3']} ({row['Top_Prob_3']*100:.1f}%)</td>
                    </tr>"""

                st.html(f"""
                <div style="background: rgba(11,18,32,0.7); border: 1px solid rgba(0,191,255,0.12); border-radius: 12px; overflow: hidden;">
                    <table style="width: 100%; border-collapse: collapse;">
                        <thead>
                            <tr style="background: rgba(26,35,51,0.7);">
                                <th style="padding: 0.6rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Record</th>
                                <th style="padding: 0.6rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">Predicted</th>
                                <th style="padding: 0.6rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">🥇 Top-1</th>
                                <th style="padding: 0.6rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">🥈 Top-2</th>
                                <th style="padding: 0.6rem 0.8rem; text-align: left; font-size: 0.68rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.1em;">🥉 Top-3</th>
                            </tr>
                        </thead>
                        <tbody>{rows_html}</tbody>
                    </table>
                </div>
                """)

            # ── Download Button ───────────────────────────────────────────────
            st.html("<br>")
            export_df = results_df[['Record_ID', 'Predicted_Attack', 'Confidence_Pct', 'Threat_Level', 'Recommendation']]
            csv_bytes = export_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Prediction Results as CSV",
                data=csv_bytes,
                file_name=f"IntelliShield_Predictions_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

else:
    st.html("""
    <div style="text-align: center; padding: 4rem 2rem; color: #475569;">
        <div style="font-size: 3rem; margin-bottom: 1rem; opacity: 0.6;">📂</div>
        <div style="font-size: 1.1rem; font-weight: 600; color: #94A3B8;">No data loaded yet</div>
        <div style="font-size: 0.88rem; margin-top: 0.5rem;">Upload a CSV or click <strong>Load Sample Test Data</strong> above to begin</div>
    </div>
    """)

render_footer()
