import joblib
import pandas as pd
import os

MODEL_PATH = os.path.join("data", "churn_model.pkl")
clf = joblib.load(MODEL_PATH)

def predict_single(input_dict):
    """
    input_dict: dict of features, e.g.
    {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        ...
        "MonthlyCharges": 70.35,
        "TotalCharges": 1397.475
    }
    """
    df = pd.DataFrame([input_dict])
    pred = clf.predict(df)[0]
    prob = clf.predict_proba(df)[0][1]
    return pred, prob
