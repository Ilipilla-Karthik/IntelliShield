import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load models
scaler = joblib.load("../saved_models/scaler.pkl")
encoder = load_model("../saved_models/encoder.keras")
hybrid_model = load_model("../saved_models/hybrid_model.keras")
label_encoder = joblib.load("../saved_models/label_encoder.pkl")


def predict_attack(df):

    # Remove label column if present
    if "label" in df.columns:
        df = df.drop(columns=["label"])

    # Scale
    X = scaler.transform(df)

    # Encode
    X = encoder.predict(X, verbose=0)

    # Predict
    predictions = hybrid_model.predict(X, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    attack_names = label_encoder.inverse_transform(predicted_classes)

    confidence = np.max(predictions, axis=1)

    return attack_names, confidence