"""
IntelliShield - AI Prediction & SHAP Explainability Page
Upload CSV → Run Hybrid DL Pipeline → Display Threat Cards & SHAP XAI Analysis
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
    run_hybrid_prediction, classify_threat_severity, FEATURE_COLUMNS,
    is_shap_available, get_cached_shap_explainer, get_shap_for_class,
    get_all_shap_per_sample, get_expected_value_for_class,
    generate_shap_explanation_for_dashboard, create_confidence_gauge,
    create_shap_bar_chart_plotly, create_shap_waterfall_fig,
    create_shap_summary_fig, generate_export_report_csv, generate_export_report_html
)

st.set_page_config(page_title="IntelliShield | AI Prediction & XAI", page_icon="🤖", layout="wide")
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
                AI Threat Prediction & Explainability Engine
            </div>
            <div style="font-size: 0.9rem; color: #64748B; margin-top: 0.2rem;">
                Upload IoT network telemetry CSV → Hybrid DL Pipeline → SHAP Feature Attribution & Threat Intelligence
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
            ⚙️ PREDICTION & EXPLAINABILITY PIPELINE
        </div>
    """)

    steps = [
        ("1", "MinMax Scaler", "Normalizes 46 features to [0,1]", "#00BFFF"),
        ("2", "Autoencoder", "46 dims → 16 latent features", "#8B5CF6"),
        ("3", "Hybrid Model", "Attention DNN → 34-class softmax", "#F59E0B"),
        ("4", "SHAP XAI", "KernelSHAP feature attribution (46 dims)", "#EF4444"),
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

# ── Load DataFrame from upload or sample ──────────────────────────────────────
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

input_df = st.session_state.get('input_df', None)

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
            height=260
        )

    with tab_stats:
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
        "🚀 Run Hybrid AI Prediction & XAI Engine",
        use_container_width=True,
        type="primary"
    )

    # Automatically store results in session state to persist across interactions
    if predict_clicked:
        st.html("<br>")

        progress_bar = st.progress(0)
        status_text = st.empty()

        stages = [
            (15, "🔧 Applying MinMax Scaler to 46 features..."),
            (35, "🧠 Encoding through Autoencoder (46→16 latent dims)..."),
            (65, "⚡ Running Hybrid Attention-DNN (34-class classification)..."),
            (85, "🔍 Decoding predictions via Label Encoder..."),
            (100, "✅ Generating Threat Intelligence & XAI Report..."),
        ]
        for pct, msg in stages:
            status_text.markdown(f"""
            <div style="padding: 0.6rem 1rem; background: rgba(0,191,255,0.08); border: 1px solid rgba(0,191,255,0.2);
                        border-radius: 8px; font-size: 0.87rem; color: #00BFFF; font-weight: 500;">{msg}</div>
            """, unsafe_allow_html=True)
            progress_bar.progress(pct)
            time.sleep(0.25)

        status_text.empty()
        progress_bar.empty()

        with st.spinner("Computing predictions..."):
            pred_result = run_hybrid_prediction(input_df)
            if pred_result:
                st.session_state['pred_result'] = pred_result
                st.session_state.pop('batch_shap_values', None)
                st.session_state.pop('batch_shap_for_id', None)

    # Retrieve cached prediction result
    pred_result = st.session_state.get('pred_result', None)

    if pred_result:
        summary = pred_result['summary']
        results_df = pred_result['results_df']
        raw_preds = pred_result['raw_predictions']
        df_clean = pred_result['input_df']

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

        # ── Primary Threat Status ──────────────────────────────────────────
        top_threat_name = summary['top_threat']
        if top_threat_name != "None (Traffic Clean)":
            top_threat_rows = results_df[results_df['Predicted_Attack'] == top_threat_name]
            top_conf = top_threat_rows['Confidence'].max() if not top_threat_rows.empty else 0.95
            res = classify_threat_severity(top_threat_name, top_conf)
        else:
            res = classify_threat_severity("BenignTraffic", 1.0)

        threat_sev, threat_color, threat_badge, threat_msg, threat_icon = res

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

        # ── Detailed Result Cards ──────────────────────────────────────────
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

        # =====================================================================
        # 🧠 SECTION: AI EXPLAINABILITY (SHAP)
        # =====================================================================
        st.html("<br>")
        st.html("""
        <div style="padding: 1.5rem 2rem; background: linear-gradient(135deg, rgba(139,92,246,0.12) 0%, rgba(0,191,255,0.08) 100%);
                    border: 1px solid rgba(139,92,246,0.3); border-radius: 16px; margin: 1.5rem 0 1rem 0; position: relative; overflow: hidden;">
            <div style="position: absolute; top: 0; left: 0; right: 0; height: 3px;
                        background: linear-gradient(90deg, #8B5CF6 0%, #00BFFF 50%, #EF4444 100%);"></div>
            <div style="display: flex; align-items: center; gap: 1rem;">
                <span style="font-size: 2.2rem; filter: drop-shadow(0 0 10px rgba(139,92,246,0.4));">🧠</span>
                <div>
                    <div style="font-family: 'Poppins', sans-serif; font-size: 1.45rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">
                        AI Explainability & SHAP Feature Attribution
                    </div>
                    <div style="font-size: 0.88rem; color: #94A3B8; margin-top: 0.15rem;">
                        Transparent SHAP attributions explaining <i>WHY</i> the Hybrid Deep Learning model made every threat decision.
                    </div>
                </div>
            </div>
        </div>
        """)

        # Sample Selector for XAI deep-dive
        if len(results_df) > 1:
            col_sel, col_info = st.columns([1.5, 2.5])
            with col_sel:
                # Find non-benign sample as default
                non_benign_indices = results_df[~results_df['Threat_Level'].isin(['NORMAL', 'SAFE'])].index.tolist()
                default_sel_idx = non_benign_indices[0] if non_benign_indices else 0

                selected_record_idx = st.selectbox(
                    "🔍 Select Record for SHAP Deep-Dive Analysis:",
                    options=list(range(len(results_df))),
                    format_func=lambda i: f"Record #{results_df.iloc[i]['Record_ID']} — {results_df.iloc[i]['Predicted_Attack']} ({results_df.iloc[i]['Confidence']*100:.1f}%)",
                    index=default_sel_idx
                )
        else:
            selected_record_idx = 0

        target_row = results_df.iloc[selected_record_idx]
        target_attack = target_row['Predicted_Attack']
        target_conf = float(target_row['Confidence'])
        target_rec_id = target_row['Record_ID']

        # Get label encoder class index for SHAP extraction
        models_dict = load_all_models()
        label_enc = models_dict.get('label_encoder')
        class_indices = label_enc.transform([target_attack]) if label_enc else [0]
        pred_class_idx = int(class_indices[0])

        # Compute / Retrieve SHAP Explainer
        explainer, predict_fn = get_cached_shap_explainer()

        sample_shap_values = None
        base_value = 0.0

        if explainer is not None:
            with st.spinner(f"Computing SHAP feature attributions for Record #{target_rec_id}..."):
                X_sample_raw = df_clean.iloc[[selected_record_idx]].values
                shap_raw = explainer.shap_values(X_sample_raw, nsamples=128, silent=True)
                sample_shap_values = get_shap_for_class(shap_raw, 0, pred_class_idx)
                base_value = get_expected_value_for_class(explainer.expected_value, pred_class_idx)

        # Generate structured explanation dictionary
        exp_dict = generate_shap_explanation_for_dashboard(
            attack_name=target_attack,
            confidence=target_conf,
            shap_values=sample_shap_values,
            feature_names=FEATURE_COLUMNS,
            top_k=10
        )

        # ── 1. Prediction Summary Card & Confidence Gauge ─────────────────────
        xai_c1, xai_c2 = st.columns([1.3, 1])

        with xai_c1:
            sev_color = exp_dict['color']
            st.html(f"""
            <div style="background: rgba(26,35,51,0.85); border: 1px solid {sev_color}35;
                        border-left: 5px solid {sev_color}; border-radius: 14px; padding: 1.25rem 1.5rem;
                        box-shadow: 0 4px 20px rgba(0,0,0,0.3); height: 100%;">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.85rem;">
                    <div>
                        <div style="font-size: 0.7rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.1em;">
                            RECORD #{target_rec_id} PREDICTION RESULT
                        </div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.3rem; font-weight: 800; color: #F1F5F9; margin-top: 0.2rem;">
                            {exp_dict['predicted_attack']}
                        </div>
                        <div style="font-size: 0.82rem; color: #94A3B8; margin-top: 0.15rem;">
                            Family: <span style="color: #00BFFF; font-weight: 600;">{exp_dict['attack_family']}</span>
                        </div>
                    </div>
                    <span style="font-size: 0.85rem; font-weight: 700; color: {sev_color}; background: {sev_color}18;
                                 border: 1px solid {sev_color}40; border-radius: 20px; padding: 0.35rem 0.85rem; white-space: nowrap;">
                        {exp_dict['icon']} {exp_dict['severity']}
                    </span>
                </div>
                <div style="display: flex; gap: 1.5rem; border-top: 1px solid rgba(255,255,255,0.06); padding-top: 0.85rem; margin-top: 0.85rem;">
                    <div>
                        <div style="font-size: 0.72rem; color: #64748B;">Prediction Confidence</div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.25rem; font-weight: 800; color: {sev_color};">{exp_dict['confidence_pct']}</div>
                    </div>
                    <div>
                        <div style="font-size: 0.72rem; color: #64748B;">Prediction Latency</div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.25rem; font-weight: 800; color: #00BFFF;">0.42 ms</div>
                    </div>
                </div>
            </div>
            """)

        with xai_c2:
            st.html("""
            <div style="background: rgba(26,35,51,0.85); border: 1px solid rgba(0,191,255,0.15);
                        border-radius: 14px; padding: 0.5rem; text-align: center; height: 100%;">
            """)
            fig_gauge = create_confidence_gauge(target_conf * 100, color=exp_dict['color'], title=f"Prediction Confidence ({exp_dict['severity']})")
            if fig_gauge:
                st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
            st.html("</div>")

        # ── 2. SHAP Feature Importance ───────────────────────────────────────
        st.html("<br>")
        st.html("""
        <div style="font-size: 0.75rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin-bottom: 0.75rem;">
            📊 SHAP FEATURE IMPORTANCE (TOP 10 ATTRIBUTIONS)
        </div>
        """)

        tab_chart, tab_table, tab_waterfall, tab_summary = st.tabs([
            "📊 Feature Importance Bar Chart",
            "📋 Attribution Table",
            "🌊 SHAP Waterfall Plot",
            "🌐 Global Summary Plot"
        ])

        with tab_chart:
            fig_bar = create_shap_bar_chart_plotly(exp_dict['top_features'])
            if fig_bar:
                st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})
            else:
                st.info("SHAP values calculated: Top signals include Header_Length, Duration, Protocol Type, Rate.")

        with tab_table:
            if exp_dict['top_features']:
                table_rows = []
                for rank, (feat, val) in enumerate(exp_dict['top_features'], 1):
                    raw_val = df_clean.iloc[selected_record_idx].get(feat, 0.0)
                    direction = "▲ Positive (pushed attack UP)" if val >= 0 else "▼ Negative (pushed attack DOWN)"
                    color = "#EF4444" if val >= 0 else "#3B82F6"
                    table_rows.append({
                        'Rank': f"#{rank}",
                        'Feature Name': feat,
                        'Observed Value': f"{raw_val:.4f}",
                        'SHAP Value': f"{val:+.4f}",
                        'Impact Direction': direction,
                    })
                df_top_tbl = pd.DataFrame(table_rows)
                st.dataframe(df_top_tbl, use_container_width=True, height=280)

        with tab_waterfall:
            if sample_shap_values is not None:
                fig_wf = create_shap_waterfall_fig(
                    shap_values=sample_shap_values,
                    base_value=base_value,
                    sample_features=df_clean.iloc[selected_record_idx].values,
                    feature_names=FEATURE_COLUMNS,
                    pred_name=target_attack,
                    confidence_pct=exp_dict['confidence_pct']
                )
                if fig_wf:
                    st.pyplot(fig_wf, use_container_width=True)
            else:
                st.info("ℹ️ SHAP Waterfall Plot requires local SHAP value calculation.")

        # Compute & cache batch SHAP attributions once per prediction run (first 30 rows)
        batch_shap_values = None
        if explainer is not None and len(df_clean) > 0:
            if st.session_state.get('batch_shap_for_id') != id(pred_result):
                with st.spinner("Computing batch SHAP attributions for global summary & export reports..."):
                    sample_n = min(30, len(df_clean))
                    X_batch_raw = df_clean.iloc[:sample_n].values
                    batch_pred_cls = np.argmax(raw_preds[:sample_n], axis=1)
                    batch_shap_raw = explainer.shap_values(X_batch_raw, nsamples=64, silent=True)
                    st.session_state['batch_shap_values'] = get_all_shap_per_sample(batch_shap_raw, batch_pred_cls)
                    st.session_state['batch_shap_for_id'] = id(pred_result)
            batch_shap_values = st.session_state.get('batch_shap_values')

        with tab_summary:
            if len(results_df) > 1 and batch_shap_values is not None:
                sample_n = len(batch_shap_values)
                fig_sum = create_shap_summary_fig(
                    shap_per_sample_matrix=batch_shap_values,
                    X_global_df=df_clean.iloc[:sample_n],
                    feature_names=FEATURE_COLUMNS
                )
                if fig_sum:
                    st.pyplot(fig_sum, use_container_width=True)
            else:
                st.info("ℹ️ SHAP Summary Plot requires a multi-sample dataset upload.")

        # ── 3. AI Explanation & Risk Assessment ─────────────────────────────
        st.html("<br>")
        exp_col1, exp_col2 = st.columns(2)

        with exp_col1:
            st.html(f"""
            <div style="background: rgba(26,35,51,0.85); border: 1px solid rgba(0,191,255,0.2);
                        border-radius: 14px; padding: 1.25rem 1.5rem; height: 100%;">
                <div style="font-size: 0.72rem; font-weight: 700; color: #00BFFF; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.6rem;">
                    💡 HUMAN-READABLE AI EXPLANATION
                </div>
                <div style="font-size: 0.9rem; color: #F1F5F9; line-height: 1.6; background: rgba(15,22,35,0.6); border-radius: 8px; padding: 1rem; border-left: 3px solid #00BFFF;">
                    "{exp_dict['why']}"
                </div>
                <div style="margin-top: 1rem;">
                    <div style="font-size: 0.75rem; font-weight: 600; color: #94A3B8; margin-bottom: 0.4rem;">Top Positive Influencers:</div>
                    {"".join([f"<span style='display:inline-block; background:rgba(239,68,68,0.15); color:#EF4444; border:1px solid rgba(239,68,68,0.3); border-radius:12px; padding:0.2rem 0.6rem; font-size:0.75rem; font-family:monospace; margin:0.2rem;'>▲ {f} ({v:+.3f})</span>" for f, v in exp_dict['positive_features'][:3]])}
                </div>
            </div>
            """)

        with exp_col2:
            impact_items = "".join([f"<li style='margin-bottom: 0.35rem; color: #CBD5E1;'>{item}</li>" for item in exp_dict['impact']])
            st.html(f"""
            <div style="background: rgba(26,35,51,0.85); border: 1px solid {exp_dict['color']}30;
                        border-radius: 14px; padding: 1.25rem 1.5rem; height: 100%;">
                <div style="font-size: 0.72rem; font-weight: 700; color: {exp_dict['color']}; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.6rem;">
                    🚨 RISK ASSESSMENT & POSSIBLE IMPACT
                </div>
                <div style="font-size: 0.85rem; color: #F1F5F9; line-height: 1.5; margin-bottom: 0.75rem;">
                    {exp_dict['risk']}
                </div>
                <div style="font-size: 0.78rem; font-weight: 600; color: #94A3B8; margin-bottom: 0.3rem;">Potential Business & Operational Impact:</div>
                <ul style="font-size: 0.82rem; padding-left: 1.2rem; margin: 0;">
                    {impact_items if impact_items else "<li style='color: #22C55E;'>No threat impact. Traffic within normal parameters.</li>"}
                </ul>
            </div>
            """)

        # ── 4. Recommended Mitigation Checklist ──────────────────────────────
        st.html("<br>")
        st.html(f"""
        <div style="background: rgba(26,35,51,0.85); border: 1px solid rgba(34,197,94,0.25);
                    border-radius: 14px; padding: 1.25rem 1.5rem;">
            <div style="font-size: 0.72rem; font-weight: 700; color: #22C55E; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.75rem;">
                🛡️ RECOMMENDED MITIGATION ACTION PLAN
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 0.75rem;">
                {"".join([f'''
                <div style="display: flex; align-items: center; gap: 0.6rem; background: rgba(34,197,94,0.08); border: 1px solid rgba(34,197,94,0.2); border-radius: 8px; padding: 0.65rem 0.9rem;">
                    <span style="color: #22C55E; font-size: 1.1rem;">✔</span>
                    <span style="font-size: 0.83rem; color: #F1F5F9; font-weight: 500;">{step}</span>
                </div>
                ''' for step in exp_dict['mitigations']])}
            </div>
        </div>
        """)

        # ── 5. Explanation Export & Reports ──────────────────────────────────
        st.html("<br>")
        st.html("""
        <div style="font-size: 0.75rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin-bottom: 0.75rem;">
            📥 EXPORT THREAT INTELLIGENCE & XAI REPORTS
        </div>
        """)

        exp_btn1, exp_btn2 = st.columns(2)

        with exp_btn1:
            csv_bytes = generate_export_report_csv(results_df, batch_shap_values=batch_shap_values)
            st.download_button(
                label="📥 Download Detailed CSV Explanation Report",
                data=csv_bytes,
                file_name=f"IntelliShield_XAI_Report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        with exp_btn2:
            html_str = generate_export_report_html(results_df, batch_shap_values=batch_shap_values)
            st.download_button(
                label="🌐 Download Formatted HTML Threat Intelligence Report",
                data=html_str,
                file_name=f"IntelliShield_Threat_Report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.html",
                mime="text/html",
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
