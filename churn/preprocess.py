import pandas as pd
import os

RAW = os.path.join("churn", "data", "Telco_customer_churn.xlsx")   # your raw file
CLEAN = os.path.join("churn", "data", "churn_clean.csv")          # output file

def preprocess():
    # Load raw data with proper encoding
    df = pd.read_excel(RAW)

    # Strip spaces from column names
    df.columns = df.columns.str.strip()

    # Convert TotalCharges to numeric (some are blank → NaN)
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")

    # Fill missing TotalCharges with 0
    df["Total Charges"] = df["Total Charges"].fillna(0)

    # Convert target Churn: Yes=1, No=0
    df["Churn"] = df["Churn Label"].map({"Yes": 1, "No": 0})

    # Drop customerID (not useful for ML)
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)

    # Save cleaned dataset
    df.to_csv(CLEAN, index=False)
    print(f"✅ Cleaned dataset saved to {CLEAN}")
    print(df.head())

if __name__ == "__main__":
    preprocess()
