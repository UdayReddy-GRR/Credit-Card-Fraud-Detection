import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Fraud Detection", layout="wide")

st.title("💳 Credit Card Fraud Detection System")

st.write("Enter transaction details below")

time = st.number_input("Time", value=0.0)
amount = st.number_input("Amount", value=0.0)

features = []

for i in range(1, 29):
    val = st.number_input(f"V{i}", value=0.0)
    features.append(val)

if st.button("Predict Transaction"):

    data = [time] + features + [amount]

    data = np.array(data).reshape(1, -1)

    data = scaler.transform(data)

    prediction = model.predict(data)

    probability = model.predict_proba(data)[0][1]

    if prediction[0] == 1:
        st.error(f"🚨 Fraud Detected! Probability: {probability:.2%}")
    else:
        st.success(f"✅ Genuine Transaction. Probability: {probability:.2%}")