"""
IntelliShield - Explainable Hybrid Deep Learning Framework for Real-Time IoT Intrusion Detection
Main Streamlit Application Entry Point
"""
import streamlit as st
import os
import sys

# Ensure the dashboard directory is on Python path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    page_title="IntelliShield | SOC Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': "IntelliShield — Explainable Hybrid Deep Learning Framework for Real-Time IoT Intrusion Detection. Final Year Engineering Project 2026."
    }
)

from utils import load_css, load_all_models

# Inject global CSS
load_css()

# Pre-load all models at startup for snappy navigation
with st.spinner("⚡ Initializing IntelliShield Neural Engine..."):
    models = load_all_models()

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.html("""
    <div style="text-align: center; padding: 1.5rem 0 1rem 0; border-bottom: 1px solid rgba(0,191,255,0.15); margin-bottom: 1rem;">
        <div style="font-size: 2.5rem; margin-bottom: 0.3rem;">🛡️</div>
        <div style="font-family: 'Poppins', sans-serif; font-size: 1.2rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.01em;">
            INTELLI<span style="color: #00BFFF;">SHIELD</span>
        </div>
        <div style="font-size: 0.75rem; color: #64748B; margin-top: 0.2rem; font-weight: 500; letter-spacing: 0.06em; text-transform: uppercase;">
            SOC Threat Intelligence Node
        </div>
    </div>
    """)

    # System Status
    st.html("""
    <div style="background: rgba(34,197,94,0.08); border: 1px solid rgba(34,197,94,0.25); border-radius: 10px; padding: 0.75rem 1rem; margin-bottom: 1.25rem; display: flex; align-items: center; gap: 0.6rem;">
        <div style="width: 8px; height: 8px; border-radius: 50%; background: #22C55E; box-shadow: 0 0 8px rgba(34,197,94,0.7); flex-shrink: 0;"></div>
        <div>
            <div style="font-size: 0.78rem; font-weight: 700; color: #22C55E; letter-spacing: 0.05em;">ALL SYSTEMS OPERATIONAL</div>
            <div style="font-size: 0.7rem; color: #64748B; margin-top: 0.1rem;">5 Models Active · Engine v2.4</div>
        </div>
    </div>
    """)

    # Navigation Labels
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em; text-transform: uppercase; padding: 0 0.25rem; margin-bottom: 0.5rem;">
        NAVIGATION
    </div>
    """)

    # Quick Stats
    st.html("<div style='margin-top: 1.5rem;'></div>")
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em; text-transform: uppercase; padding: 0 0.25rem; margin-bottom: 0.75rem;">
        DATASET INTELLIGENCE
    </div>
    """)

    stats = [
        ("📦", "5.49M", "Records"),
        ("🔬", "46", "Features"),
        ("⚔️", "34", "Attack Classes"),
        ("🧠", "5", "AI Models"),
    ]
    for icon, val, label in stats:
        st.html(f"""
        <div style="display: flex; align-items: center; justify-content: space-between;
                    background: rgba(26,35,51,0.6); border: 1px solid rgba(0,191,255,0.1);
                    border-radius: 8px; padding: 0.55rem 0.9rem; margin-bottom: 0.4rem;">
            <div style="display: flex; align-items: center; gap: 0.5rem;">
                <span style="font-size: 0.95rem;">{icon}</span>
                <span style="font-size: 0.8rem; color: #94A3B8; font-weight: 500;">{label}</span>
            </div>
            <span style="font-size: 0.9rem; font-weight: 700; color: #00BFFF; font-family: 'Poppins', sans-serif;">{val}</span>
        </div>
        """)

    # Model status chips
    st.html("<div style='margin-top: 1.25rem;'></div>")
    st.html("""
    <div style="font-size: 0.7rem; font-weight: 700; color: #475569; letter-spacing: 0.12em; text-transform: uppercase; padding: 0 0.25rem; margin-bottom: 0.75rem;">
        ACTIVE THREAT MODELS
    </div>
    """)

    model_names = ["Decision Tree", "Random Forest", "Deep Neural Net", "Attention DNN", "⭐ Hybrid Model"]
    loaded_flags = [
        models.get('decision_tree') is not None,
        models.get('random_forest') is not None,
        models.get('dnn_model') is not None,
        models.get('attention_dnn') is not None,
        models.get('hybrid_model') is not None
    ]
    for mname, loaded in zip(model_names, loaded_flags):
        color = "#22C55E" if loaded else "#EF4444"
        dot = "●" if loaded else "○"
        st.html(f"""
        <div style="display: flex; align-items: center; gap: 0.5rem; padding: 0.4rem 0.6rem; margin-bottom: 0.25rem;">
            <span style="color: {color}; font-size: 0.75rem;">{dot}</span>
            <span style="font-size: 0.82rem; color: {'#F1F5F9' if loaded else '#64748B'}; font-weight: 500;">{mname}</span>
        </div>
        """)

    # Footer in sidebar
    st.html("""
    <div style="position: absolute; bottom: 1rem; left: 0; right: 0; padding: 0.75rem 1rem; border-top: 1px solid rgba(0,191,255,0.1); text-align: center;">
        <div style="font-size: 0.72rem; color: #475569;">
            <span style="color: #00BFFF; font-weight: 600;">Final Year Project</span><br>
            <span>Engineering · AI & Cybersecurity</span>
        </div>
    </div>
    """)

# ── Main Body Redirect ───────────────────────────────────────────────────────
st.html("""
<div style="display: flex; flex-direction: column; align-items: center; justify-content: center;
            min-height: 60vh; text-align: center; padding: 4rem 2rem; gap: 1.5rem;">

    <div style="font-size: 4rem; filter: drop-shadow(0 0 24px rgba(0,191,255,0.45));">🛡️</div>

    <div style="font-family: 'Poppins', sans-serif; font-size: 2.8rem; font-weight: 800;
                background: linear-gradient(135deg, #FFFFFF 30%, #00BFFF 65%, #8B5CF6 100%);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                letter-spacing: -0.03em; line-height: 1.1;">
        IntelliShield
    </div>

    <div style="font-size: 1.05rem; color: #64748B; max-width: 540px; line-height: 1.7; font-weight: 400;">
        Explainable Hybrid Deep Learning Framework for<br>
        <span style="color: #00BFFF; font-weight: 600;">Real-Time IoT Intrusion Detection</span>
    </div>

    <div style="display: flex; align-items: center; gap: 0.5rem; background: rgba(34,197,94,0.1);
                border: 1px solid rgba(34,197,94,0.3); border-radius: 20px; padding: 0.4rem 1rem;">
        <div style="width: 7px; height: 7px; border-radius: 50%; background: #22C55E;
                    box-shadow: 0 0 8px rgba(34,197,94,0.8); animation: pulse 1.8s infinite;"></div>
        <span style="font-size: 0.85rem; font-weight: 600; color: #22C55E;">All Neural Engines Online</span>
    </div>

    <div style="margin-top: 0.5rem; padding: 1rem 1.5rem; background: rgba(26,35,51,0.6);
                border: 1px solid rgba(0,191,255,0.15); border-radius: 12px; max-width: 380px;">
        <p style="margin: 0; color: #94A3B8; font-size: 0.9rem;">
            👈 Select a module from the <strong style="color: #F1F5F9;">sidebar</strong> to begin threat analysis
        </p>
    </div>
</div>
""")