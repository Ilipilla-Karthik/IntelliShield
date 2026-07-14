import streamlit as st

st.set_page_config(layout="wide")

st.title("🏠 Home")

st.success("🟢 System Status : ACTIVE")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset", "5.49M")
col2.metric("Features", "46")
col3.metric("Attack Classes", "34")
col4.metric("Models", "5")

st.divider()

st.subheader("Implemented Models")

st.write("✅ Decision Tree")
st.write("✅ Random Forest")
st.write("✅ Deep Neural Network")
st.write("✅ Attention DNN")
st.write("✅ Hybrid Model")

st.divider()

st.subheader("Project Workflow")

st.markdown("""
1. Dataset Collection
2. Exploratory Data Analysis
3. Preprocessing
4. Machine Learning
5. Deep Learning
6. Hybrid Model
7. Explainability
8. Real-Time Detection
""")