import pandas as pd
import os

RAW = os.path.join("churn", "data", "Telco_customer_churn.xlsx")   
CLEAN = os.path.join("churn", "data", "churn_clean.csv")          # output file

def preprocess():
    df = pd.read_excel(RAW)
    df.columns = df.columns.str.strip()
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"] = df["Total Charges"].fillna(0)
    df["Churn"] = df["Churn Label"].map({"Yes": 1, "No": 0})
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)
    df.to_csv(CLEAN, index=False)
    print(f"✅ Cleaned dataset saved to {CLEAN}")
    print(df.head())

if __name__ == "__main__":
    preprocess()
