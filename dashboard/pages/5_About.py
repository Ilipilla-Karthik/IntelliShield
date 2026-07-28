"""
IntelliShield - About Page
Architecture, technology stack, dataset info, research context, and developer credentials.
"""
import streamlit as st
import plotly.graph_objects as go
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import load_css, render_footer

st.set_page_config(page_title="IntelliShield | About", page_icon="ℹ️", layout="wide")
load_css()

# ── Page Header ──────────────────────────────────────────────────────────────
st.html("""
<div style="padding: 1.75rem 2rem; background: linear-gradient(135deg, rgba(34,197,94,0.06) 0%, rgba(0,191,255,0.04) 100%);
            border: 1px solid rgba(34,197,94,0.18); border-radius: 16px; margin-bottom: 1.75rem; position: relative; overflow: hidden;">
    <div style="position: absolute; top: 0; left: 0; right: 0; height: 2px;
                background: linear-gradient(90deg, transparent 0%, #22C55E 40%, #00BFFF 80%, transparent 100%);"></div>
    <div style="display: flex; align-items: center; gap: 1rem;">
        <span style="font-size: 2.5rem;">ℹ️</span>
        <div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.6rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">
                Project Architecture & Research Context
            </div>
            <div style="font-size: 0.9rem; color: #64748B; margin-top: 0.2rem;">
                IntelliShield: Explainable Hybrid Deep Learning Framework for Real-Time IoT Intrusion Detection
            </div>
        </div>
    </div>
</div>
""")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🏗️ Architecture", "📚 Research", "🗄️ Dataset", "👤 Developer"])

# ─── TAB 1: ARCHITECTURE ─────────────────────────────────────────────────────
with tab1:
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin: 1rem 0 0.75rem 0;">🏗️ HYBRID MODEL ARCHITECTURE</div>
    """)

    # Architecture diagram using Plotly Sankey
    label_list = [
        "Raw IoT Traffic", "46 Features", "MinMax Scaler",
        "Autoencoder\n(Encoder)", "16-dim Latent\nRepresentation",
        "Attention\nMechanism", "Deep Neural\nNetwork (DNN)",
        "Softmax Output", "34 Attack Classes"
    ]
    source = [0, 1, 2, 3, 4, 5, 6, 7]
    target = [1, 2, 3, 4, 5, 6, 7, 8]
    value  = [46, 46, 46, 16, 16, 16, 34, 34]

    node_colors = [
        '#334155', '#00BFFF', '#0088CC',
        '#8B5CF6', '#A78BFA',
        '#F59E0B', '#3B82F6',
        '#22C55E', '#16A34A'
    ]

    fig_arch = go.Figure(go.Sankey(
        arrangement='snap',
        node=dict(
            pad=20, thickness=22, line=dict(color='rgba(0,0,0,0)', width=0),
            label=label_list,
            color=node_colors,
            hovertemplate='<b>%{label}</b><extra></extra>'
        ),
        link=dict(
            source=source, target=target, value=value,
            color=['rgba(0,191,255,0.3)', 'rgba(0,191,255,0.3)', 'rgba(139,92,246,0.3)',
                   'rgba(167,139,250,0.3)', 'rgba(245,158,11,0.3)', 'rgba(59,130,246,0.3)',
                   'rgba(34,197,94,0.3)', 'rgba(34,197,94,0.4)'],
            hovertemplate='Data flow: %{value} dimensions<extra></extra>'
        )
    ))
    fig_arch.update_layout(
        title=dict(text="IntelliShield Hybrid Model Data Flow", font=dict(color='#94A3B8', size=14, family='Poppins'), x=0.01),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter', color='#F1F5F9', size=11),
        margin=dict(t=40, b=20, l=20, r=20), height=380
    )
    st.plotly_chart(fig_arch, use_container_width=True, config={'displayModeBar': False})

    # Step-by-step architecture breakdown
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin: 1.5rem 0 0.75rem 0;">📐 COMPONENT BREAKDOWN</div>
    """)

    arch_components = [
        ("🔧", "MinMax Scaler", "#00BFFF",
         "Normalizes 46 IoT network features to [0,1] range for stable neural network training. Trained on 70% of CIC-IoT 2023 dataset.",
         ["Input: 46 raw features", "Output: 46 normalized", "Fitted on train set"]),
        ("🤖", "Autoencoder (Encoder)", "#8B5CF6",
         "Unsupervised feature compression. The encoder subnet maps 46 input features to a compact 16-dimensional latent space capturing the most discriminative IoT network patterns.",
         ["Input: 46 dims", "Latent: 16 dims", "Layers: Dense(32) → Dense(16)"]),
        ("✨", "Attention Mechanism", "#F59E0B",
         "Channel attention layer that dynamically weights the 16 latent dimensions, helping the classifier focus on the most relevant encoded features per attack class.",
         ["Input: 16 latent dims", "Self-attention: 16→16", "Weighted feature selection"]),
        ("🧠", "Deep Neural Network", "#3B82F6",
         "Multi-layer perceptron classifier taking attended latent features through dense layers with BatchNorm and Dropout for regularization, culminating in 34-class classification.",
         ["Input: 16 attended dims", "Hidden: 64→32", "Output: 34-class softmax"]),
        ("🔍", "XAI Engine", "#22C55E",
         "Explainability layer computes per-prediction confidence scores, top-3 candidate classes, and feature attribution signals for analyst-facing threat justification.",
         ["Confidence scores", "Top-3 candidates", "Feature attribution"]),
    ]

    ac_cols = st.columns(len(arch_components))
    for col, (icon, name, color, desc, chips) in zip(ac_cols, arch_components):
        chips_html = "".join([f'<div style="font-size: 0.68rem; background: {color}10; border: 1px solid {color}30; color: {color}; border-radius: 5px; padding: 0.2rem 0.5rem; margin-bottom: 0.25rem;">{c}</div>' for c in chips])
        with col:
            st.html(f"""
            <div style="background: rgba(26,35,51,0.8); border: 1px solid {color}25; border-top: 2px solid {color};
                        border-radius: 12px; padding: 1.25rem 1rem; height: 100%;">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">{icon}</div>
                <div style="font-family: Poppins; font-size: 0.88rem; font-weight: 700; color: #F1F5F9; margin-bottom: 0.5rem;">{name}</div>
                <div style="font-size: 0.78rem; color: #94A3B8; line-height: 1.6; margin-bottom: 0.75rem;">{desc}</div>
                {chips_html}
            </div>
            """)

    # Tech Stack
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                text-transform: uppercase; margin: 1.5rem 0 0.75rem 0;">⚙️ TECHNOLOGY STACK</div>
    """)

    tech_stack = [
        ("🐍", "Python 3.11", "Core Language", "#3B82F6"),
        ("🧠", "TensorFlow 2.21", "Deep Learning Framework", "#F59E0B"),
        ("📊", "Scikit-Learn", "Classical ML & Preprocessing", "#22C55E"),
        ("🌊", "Streamlit 1.59", "SOC Dashboard UI", "#EF4444"),
        ("📈", "Plotly 6.9", "Interactive Visualizations", "#8B5CF6"),
        ("🐼", "Pandas", "Data Manipulation", "#06B6D4"),
        ("🔢", "NumPy", "Numerical Computing", "#F97316"),
        ("💾", "Joblib", "Model Serialization", "#94A3B8"),
    ]

    tech_cols = st.columns(4)
    for i, (icon, name, role, color) in enumerate(tech_stack):
        with tech_cols[i % 4]:
            st.html(f"""
            <div style="background: rgba(26,35,51,0.7); border: 1px solid {color}20;
                        border-radius: 10px; padding: 0.85rem 1rem; margin-bottom: 0.75rem;
                        display: flex; align-items: center; gap: 0.75rem;">
                <span style="font-size: 1.5rem; flex-shrink: 0;">{icon}</span>
                <div>
                    <div style="font-size: 0.85rem; font-weight: 700; color: #F1F5F9;">{name}</div>
                    <div style="font-size: 0.72rem; color: #64748B;">{role}</div>
                </div>
                <div style="margin-left: auto; width: 8px; height: 8px; background: {color}; border-radius: 50%;"></div>
            </div>
            """)

# ─── TAB 2: RESEARCH ─────────────────────────────────────────────────────────
with tab2:
    r_left, r_right = st.columns([1.2, 1])

    with r_left:
        st.html("""
        <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin-bottom: 0.75rem;">🎯 PROJECT OBJECTIVES</div>
        """)

        objectives = [
            ("🔍", "Multi-Class Threat Classification", "Accurately classify network traffic into 34 IoT attack categories including DDoS, Mirai Botnet, Reconnaissance, Injection, and MITM attacks."),
            ("🧠", "Hybrid Deep Learning Architecture", "Design and implement a novel Autoencoder + Attention-DNN hybrid model that outperforms standalone deep learning approaches in generalization."),
            ("🔬", "Explainability (XAI)", "Integrate interpretability mechanisms to provide human-readable justifications for every threat classification — critical for real-world SOC adoption."),
            ("⚡", "Real-Time Edge Deployment", "Build a production-ready Streamlit SOC dashboard that processes IoT network telemetry in near real-time with sub-millisecond inference latency."),
            ("📊", "Comprehensive Benchmarking", "Systematically compare 5 model architectures (Decision Tree, Random Forest, DNN, Attention-DNN, Hybrid) across 6 performance metrics."),
        ]

        for icon, title, desc in objectives:
            st.html(f"""
            <div style="background: rgba(26,35,51,0.7); border: 1px solid rgba(0,191,255,0.12);
                        border-left: 3px solid #00BFFF; border-radius: 10px; padding: 1rem 1.1rem; margin-bottom: 0.65rem;">
                <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.35rem;">
                    <span style="font-size: 1.1rem;">{icon}</span>
                    <div style="font-size: 0.88rem; font-weight: 700; color: #F1F5F9;">{title}</div>
                </div>
                <div style="font-size: 0.82rem; color: #94A3B8; line-height: 1.6;">{desc}</div>
            </div>
            """)

    with r_right:
        st.html("""
        <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin-bottom: 0.75rem;">❗ RESEARCH GAP & NOVELTY</div>
        """)

        # Research Gap
        st.html("""
        <div style="background: rgba(239,68,68,0.06); border: 1px solid rgba(239,68,68,0.2); border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem;">
            <div style="font-size: 0.8rem; font-weight: 700; color: #EF4444; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.7rem;">🚧 Existing Limitations</div>
            <ul style="margin: 0; padding-left: 1.2rem; color: #94A3B8; font-size: 0.83rem; line-height: 1.8;">
                <li>Most NIDS systems only handle binary (attack/benign) classification</li>
                <li>Classical ML models (DT, RF) overfit to training device profiles</li>
                <li>Deep learning models are "black box" — unacceptable for regulated SOC environments</li>
                <li>Lack of unified framework for IoT-specific latent feature learning</li>
                <li>No publicly available explainable hybrid model for 34-class IoT threat detection</li>
            </ul>
        </div>
        """)

        # Novelty
        st.html("""
        <div style="background: rgba(34,197,94,0.06); border: 1px solid rgba(34,197,94,0.2); border-radius: 12px; padding: 1.25rem;">
            <div style="font-size: 0.8rem; font-weight: 700; color: #22C55E; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.7rem;">✨ IntelliShield Contributions</div>
            <ul style="margin: 0; padding-left: 1.2rem; color: #94A3B8; font-size: 0.83rem; line-height: 1.8;">
                <li><strong style="color: #F1F5F9;">Autoencoder feature extraction</strong> — unsupervised 46→16 dimension reduction capturing IoT-specific patterns</li>
                <li><strong style="color: #F1F5F9;">Attention mechanism</strong> — dynamically weights latent features per classification task</li>
                <li><strong style="color: #F1F5F9;">34-class hybrid classifier</strong> — broadest IoT threat coverage in literature</li>
                <li><strong style="color: #F1F5F9;">Integrated XAI engine</strong> — per-prediction confidence + feature attribution</li>
                <li><strong style="color: #F1F5F9;">Production SOC dashboard</strong> — first end-to-end explainable IoT IDS deployment UI</li>
            </ul>
        </div>
        """)

        # Existing methods comparison
        st.html("""
        <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin: 1.25rem 0 0.5rem 0;">📌 COMPARED APPROACHES</div>
        """)

        methods = [
            ("CICFlowMeter + RF", "Binary only, no XAI", "#EF4444"),
            ("KDD99 SVM", "Outdated features, no DL", "#EF4444"),
            ("Autoencoder-only", "No classification head", "#F59E0B"),
            ("Standard DNN", "Black box, 91.9% acc", "#F59E0B"),
            ("IntelliShield Hybrid", "34-class + XAI + SOC UI", "#22C55E"),
        ]

        for method, desc, color in methods:
            st.html(f"""
            <div style="display: flex; align-items: center; gap: 0.65rem; padding: 0.55rem 0.75rem;
                        background: rgba(26,35,51,0.6); border-radius: 8px; margin-bottom: 0.35rem;">
                <div style="width: 7px; height: 7px; background: {color}; border-radius: 50%; flex-shrink: 0;"></div>
                <div>
                    <span style="font-size: 0.82rem; font-weight: 600; color: {'#F1F5F9' if color == '#22C55E' else '#94A3B8'};">{method}</span>
                    <span style="font-size: 0.75rem; color: #64748B; margin-left: 0.4rem;">— {desc}</span>
                </div>
            </div>
            """)

# ─── TAB 3: DATASET ──────────────────────────────────────────────────────────
with tab3:
    d1, d2 = st.columns([1.2, 1])

    with d1:
        st.html("""
        <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin-bottom: 0.75rem;">🗄️ DATASET INFORMATION</div>
        """)

        st.html("""
        <div style="background: rgba(26,35,51,0.8); border: 1px solid rgba(0,191,255,0.15); border-radius: 14px; padding: 1.5rem; margin-bottom: 1rem;">
            <div style="font-family: Poppins; font-size: 1.1rem; font-weight: 700; color: #FFFFFF; margin-bottom: 0.3rem;">CIC-IoT 2023 Dataset</div>
            <div style="font-size: 0.82rem; color: #64748B; margin-bottom: 1rem;">Canadian Institute for Cybersecurity — University of New Brunswick</div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.65rem;">
                <div style="background: rgba(0,191,255,0.07); border: 1px solid rgba(0,191,255,0.2); border-radius: 8px; padding: 0.75rem;">
                    <div style="font-family: Poppins; font-size: 1.3rem; font-weight: 800; color: #00BFFF;">5.49M</div>
                    <div style="font-size: 0.72rem; color: #64748B; margin-top: 0.1rem;">Total Records</div>
                </div>
                <div style="background: rgba(139,92,246,0.07); border: 1px solid rgba(139,92,246,0.2); border-radius: 8px; padding: 0.75rem;">
                    <div style="font-family: Poppins; font-size: 1.3rem; font-weight: 800; color: #A78BFA;">46</div>
                    <div style="font-size: 0.72rem; color: #64748B; margin-top: 0.1rem;">Network Features</div>
                </div>
                <div style="background: rgba(239,68,68,0.07); border: 1px solid rgba(239,68,68,0.2); border-radius: 8px; padding: 0.75rem;">
                    <div style="font-family: Poppins; font-size: 1.3rem; font-weight: 800; color: #EF4444;">34</div>
                    <div style="font-size: 0.72rem; color: #64748B; margin-top: 0.1rem;">Attack Classes</div>
                </div>
                <div style="background: rgba(34,197,94,0.07); border: 1px solid rgba(34,197,94,0.2); border-radius: 8px; padding: 0.75rem;">
                    <div style="font-family: Poppins; font-size: 1.3rem; font-weight: 800; color: #22C55E;">70/15/15</div>
                    <div style="font-size: 0.72rem; color: #64748B; margin-top: 0.1rem;">Train/Val/Test Split</div>
                </div>
            </div>
        </div>
        """)

        # Attack categories
        attack_cats = {
            "DDoS Attacks (9)": ["DDoS-SYN_Flood", "DDoS-UDP_Flood", "DDoS-HTTP_Flood", "DDoS-ICMP_Flood", "DDoS-TCP_Flood",
                                 "DDoS-PSHACK_Flood", "DDoS-RSTFINFlood", "DDoS-ACK_Fragmentation", "DDoS-SynonymousIP_Flood"],
            "DoS Attacks (4)": ["DoS-SYN_Flood", "DoS-UDP_Flood", "DoS-HTTP_Flood", "DoS-TCP_Flood"],
            "Recon / Scanning (4)": ["Recon-PortScan", "Recon-OSScan", "Recon-PingSweep", "Recon-HostDiscovery"],
            "Mirai Botnet (3)": ["Mirai-greeth_flood", "Mirai-greip_flood", "Mirai-udpplain"],
            "DDoS Fragmentation (3)": ["DDoS-ICMP_Fragmentation", "DDoS-UDP_Fragmentation", "DDoS-SlowLoris"],
            "Web Attacks (3)": ["XSS", "SqlInjection", "CommandInjection"],
            "Network Attacks (4)": ["MITM-ArpSpoofing", "DNS_Spoofing", "DictionaryBruteForce", "VulnerabilityScan"],
            "Malware (4)": ["Backdoor_Malware", "BrowserHijacking", "Uploading_Attack", "BenignTraffic"],
        }

        for cat, attacks in attack_cats.items():
            color_map = {
                "DDoS": "#EF4444", "DoS": "#F97316", "Recon": "#F59E0B",
                "Mirai": "#EC4899", "DDoS Frag": "#8B5CF6", "Web": "#06B6D4",
                "Net": "#3B82F6", "Malware": "#EF4444"
            }
            cat_prefix = cat.split()[0]
            c = "#EF4444" if "DDoS" in cat or "DoS" in cat or "Malware" in cat else \
                "#F59E0B" if "Recon" in cat else \
                "#EC4899" if "Mirai" in cat else \
                "#8B5CF6" if "Frag" in cat else "#3B82F6"
            atk_chips = " ".join([f'<span style="font-size: 0.68rem; background: rgba(255,255,255,0.05); color: #94A3B8; border-radius: 4px; padding: 0.1rem 0.35rem;">{a}</span>' for a in attacks])
            st.html(f"""
            <div style="margin-bottom: 0.4rem; padding: 0.5rem 0.75rem; background: rgba(26,35,51,0.5);
                        border-left: 2px solid {c}; border-radius: 6px;">
                <div style="font-size: 0.75rem; font-weight: 700; color: {c}; margin-bottom: 0.25rem;">{cat}</div>
                <div style="display: flex; flex-wrap: wrap; gap: 0.25rem;">{atk_chips}</div>
            </div>
            """)

    with d2:
        st.html("""
        <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin-bottom: 0.75rem;">🔬 FEATURE CATEGORIES</div>
        """)

        feat_cats = [
            ("🌊 Flow Statistics", "#00BFFF", ["flow_duration", "Rate", "Srate", "Drate", "IAT", "Number"]),
            ("📦 Packet Stats", "#8B5CF6", ["Tot sum", "Min", "Max", "AVG", "Std", "Tot size"]),
            ("🚩 TCP Flags", "#EF4444", ["fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number", "ece_flag_number", "cwr_flag_number"]),
            ("📡 Protocol Types", "#22C55E", ["HTTP", "HTTPS", "DNS", "TCP", "UDP", "ICMP", "ARP", "DHCP", "SSH", "IRC", "SMTP", "Telnet", "LLC", "IPv"]),
            ("🔢 Header & Misc", "#F59E0B", ["Header_Length", "Protocol Type", "Duration", "Magnitue", "Radius", "Covariance", "Variance", "Weight"]),
        ]

        for cat_name, color, feats in feat_cats:
            feat_chips = " ".join([f'<span style="font-size: 0.68rem; background: {color}10; color: {color}; border: 1px solid {color}25; border-radius: 4px; padding: 0.15rem 0.4rem;">{f}</span>' for f in feats])
            st.html(f"""
            <div style="background: rgba(26,35,51,0.7); border: 1px solid {color}20;
                        border-radius: 10px; padding: 0.9rem 1rem; margin-bottom: 0.6rem;">
                <div style="font-size: 0.8rem; font-weight: 700; color: {color}; margin-bottom: 0.45rem;">{cat_name}</div>
                <div style="display: flex; flex-wrap: wrap; gap: 0.3rem;">{feat_chips}</div>
            </div>
            """)

        # Preprocessing steps
        st.html("""
        <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin: 1rem 0 0.5rem 0;">🔧 PREPROCESSING PIPELINE</div>
        """)

        prep_steps = [
            ("Missing Value Imputation", "Median imputation for numeric features"),
            ("Infinity Handling", "Replace ±inf with NaN then median"),
            ("Label Encoding", "LabelEncoder for 34 attack class names → integers"),
            ("MinMax Scaling", "Feature normalization to [0, 1] range"),
            ("70/15/15 Split", "Stratified split preserving class balance"),
        ]
        for step, desc in prep_steps:
            st.html(f"""
            <div style="display: flex; align-items: flex-start; gap: 0.6rem; padding: 0.5rem 0.6rem;
                        background: rgba(26,35,51,0.5); border-radius: 7px; margin-bottom: 0.3rem;">
                <div style="width: 6px; height: 6px; background: #00BFFF; border-radius: 50%; flex-shrink: 0; margin-top: 0.4rem;"></div>
                <div>
                    <span style="font-size: 0.82rem; font-weight: 600; color: #F1F5F9;">{step}:</span>
                    <span style="font-size: 0.78rem; color: #64748B; margin-left: 0.3rem;">{desc}</span>
                </div>
            </div>
            """)

# ─── TAB 4: DEVELOPER ────────────────────────────────────────────────────────
with tab4:
    dev1, dev2 = st.columns([1, 1.2])

    with dev1:
        st.html("""
        <div style="background: linear-gradient(145deg, rgba(26,35,51,0.9) 0%, rgba(15,22,35,0.95) 100%);
                    border: 1px solid rgba(0,191,255,0.2); border-radius: 16px; padding: 2rem; text-align: center; position: relative; overflow: hidden;">
            <div style="position: absolute; top: 0; left: 0; right: 0; height: 3px;
                        background: linear-gradient(90deg, transparent, #00BFFF, #8B5CF6, transparent);"></div>
            <div style="width: 90px; height: 90px; background: linear-gradient(135deg, #00BFFF, #8B5CF6);
                        border-radius: 50%; margin: 0 auto 1.2rem auto; display: flex; align-items: center;
                        justify-content: center; font-size: 2.5rem; box-shadow: 0 0 24px rgba(0,191,255,0.35);">🎓</div>
            <div style="font-family: Poppins; font-size: 1.3rem; font-weight: 800; color: #FFFFFF; margin-bottom: 0.25rem;">
                Final Year Engineering Student
            </div>
            <div style="font-size: 0.85rem; color: #64748B; margin-bottom: 1.25rem;">
                AI & Cybersecurity Specialization
            </div>
            <div style="display: flex; flex-direction: column; gap: 0.5rem; text-align: left; margin-top: 1rem;">
                <div style="display: flex; gap: 0.6rem; padding: 0.5rem 0.6rem; background: rgba(255,255,255,0.04); border-radius: 7px;">
                    <span style="font-size: 0.9rem;">🎓</span>
                    <div>
                        <div style="font-size: 0.75rem; color: #64748B;">Degree</div>
                        <div style="font-size: 0.83rem; color: #F1F5F9; font-weight: 600;">B.E. / B.Tech — Computer Science Engineering</div>
                    </div>
                </div>
                <div style="display: flex; gap: 0.6rem; padding: 0.5rem 0.6rem; background: rgba(255,255,255,0.04); border-radius: 7px;">
                    <span style="font-size: 0.9rem;">🔬</span>
                    <div>
                        <div style="font-size: 0.75rem; color: #64748B;">Specialization</div>
                        <div style="font-size: 0.83rem; color: #F1F5F9; font-weight: 600;">Deep Learning, Cybersecurity, IoT Networks</div>
                    </div>
                </div>
                <div style="display: flex; gap: 0.6rem; padding: 0.5rem 0.6rem; background: rgba(255,255,255,0.04); border-radius: 7px;">
                    <span style="font-size: 0.9rem;">📅</span>
                    <div>
                        <div style="font-size: 0.75rem; color: #64748B;">Academic Year</div>
                        <div style="font-size: 0.83rem; color: #F1F5F9; font-weight: 600;">Final Year — 2026/2027</div>
                    </div>
                </div>
                <div style="display: flex; gap: 0.6rem; padding: 0.5rem 0.6rem; background: rgba(255,255,255,0.04); border-radius: 7px;">
                    <span style="font-size: 0.9rem;">📂</span>
                    <div>
                        <div style="font-size: 0.75rem; color: #64748B;">Repository</div>
                        <div style="font-size: 0.83rem; color: #00BFFF; font-weight: 600;">Ilipilla-Karthik/IntelliShield</div>
                    </div>
                </div>
            </div>
            <div style="display: flex; gap: 0.6rem; margin-top: 1.25rem;">
                <a href="https://github.com/Ilipilla-Karthik" target="_blank" style="flex: 1; text-decoration: none; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); color: #F1F5F9; padding: 0.5rem; border-radius: 7px; font-size: 0.82rem; font-weight: 600; text-align: center;">💻 GitHub</a>
                <a href="https://linkedin.com" target="_blank" style="flex: 1; text-decoration: none; background: rgba(0,191,255,0.1); border: 1px solid rgba(0,191,255,0.25); color: #00BFFF; padding: 0.5rem; border-radius: 7px; font-size: 0.82rem; font-weight: 600; text-align: center;">👔 LinkedIn</a>
            </div>
        </div>
        """)

    with dev2:
        st.html("""
        <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em;
                    text-transform: uppercase; margin-bottom: 0.75rem;">🚀 PROJECT MILESTONES</div>
        """)

        milestones = [
            ("Q1 2025", "✅", "Dataset Acquisition", "Obtained CIC-IoT 2023 — 5.49M records, 34 attack classes"),
            ("Q1 2025", "✅", "Exploratory Data Analysis", "Analyzed feature distributions, class imbalance, correlation matrices"),
            ("Q2 2025", "✅", "Classical ML Baseline", "Decision Tree (99.2%) and Random Forest (98.9%) benchmarked"),
            ("Q2 2025", "✅", "Deep Learning Models", "DNN (91.9%) and Attention-DNN (96.0%) implemented and evaluated"),
            ("Q3 2025", "✅", "Autoencoder Design", "46→16 dimensional latent IoT feature extractor trained"),
            ("Q3 2025", "✅", "Hybrid Model", "Combined Autoencoder + Attention DNN — 86% test accuracy"),
            ("Q4 2025", "✅", "XAI Integration", "Confidence scoring, top-3 candidates, feature attribution"),
            ("Q1 2026", "✅", "SOC Dashboard", "Streamlit production dashboard — this application"),
            ("Q2 2026", "🔄", "Final Submission", "Report writing, viva preparation, project presentation"),
        ]

        for date, status, title, desc in milestones:
            color = "#22C55E" if status == "✅" else "#F59E0B"
            bg = "rgba(34,197,94,0.06)" if status == "✅" else "rgba(245,158,11,0.06)"
            border = "rgba(34,197,94,0.2)" if status == "✅" else "rgba(245,158,11,0.2)"
            st.html(f"""
            <div style="display: flex; gap: 0.75rem; padding: 0.7rem 0.85rem; background: {bg}; border: 1px solid {border};
                        border-radius: 8px; margin-bottom: 0.4rem;">
                <span style="font-size: 1rem; flex-shrink: 0;">{status}</span>
                <div style="flex: 1;">
                    <div style="display: flex; align-items: center; gap: 0.5rem;">
                        <span style="font-size: 0.83rem; font-weight: 700; color: #F1F5F9;">{title}</span>
                        <span style="font-size: 0.68rem; color: {color}; background: {color}15; border: 1px solid {color}30; border-radius: 4px; padding: 0.1rem 0.4rem;">{date}</span>
                    </div>
                    <div style="font-size: 0.75rem; color: #64748B; margin-top: 0.15rem;">{desc}</div>
                </div>
            </div>
            """)

render_footer()
