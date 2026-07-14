import streamlit as st

st.set_page_config(
    page_title="IntelliShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🛡 IntelliShield")
st.markdown("## AI Powered IoT Intrusion Detection System")

st.sidebar.success("Navigation")

st.info("Select a page from the sidebar.")