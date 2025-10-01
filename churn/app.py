import streamlit as st
import pandas as pd
import joblib
import os

MODEL_PATH = os.path.join("churn" ,"data", "churn_model.pkl")
clf = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Churn Predictor", layout="wide")
st.title("📉 Customer Churn Prediction")

st.write("Fill out customer details to predict if they are likely to churn.")

# Collect inputs dynamically from model training data
# (load cleaned data to know columns)
cleaned = pd.read_csv(os.path.join("churn" ,"data", "churn_clean.csv"))
target = "Churn"
features = [c for c in cleaned.columns if c != target]

user_input = {}
for col in features:
    if cleaned[col].dtype == "O":  # categorical
        val = st.selectbox(col, cleaned[col].unique())
    else:  # numeric
        val = st.number_input(col, float(cleaned[col].min()), float(cleaned[col].max()), float(cleaned[col].mean()))
    user_input[col] = val

if st.button("Predict"):
    df = pd.DataFrame([user_input])
    pred = clf.predict(df)[0]
    prob = clf.predict_proba(df)[0][1]
    if pred == 1:
        st.error(f"⚠️ This customer is likely to churn (probability {prob:.2f})")
    else:
        st.success(f"✅ This customer is likely to stay (probability {1-prob:.2f})")
