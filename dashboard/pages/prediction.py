import streamlit as st
import pandas as pd

from utils import predict_attack

st.title("🤖 AI Prediction")

uploaded_file = st.file_uploader(
    "Upload Network Traffic CSV",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")

    st.dataframe(df.head())

    if st.button("Predict"):

        attacks, confidence = predict_attack(df)

        st.success("Prediction Completed")

        result = pd.DataFrame({
            "Predicted Attack": attacks,
            "Confidence": confidence
        })

        st.dataframe(result)

        st.download_button(
            "Download Results",
            result.to_csv(index=False),
            file_name="prediction.csv",
            mime="text/csv"
        )