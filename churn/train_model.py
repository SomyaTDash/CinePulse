import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

DATA = os.path.join("churn" ,"data", "churn_clean.csv")
OUT = os.path.join("churn" ,"data", "churn_model.pkl")

def train():
    df = pd.read_csv(DATA)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Identify categorical + numeric columns
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    # Preprocessor
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    # Pipeline
    clf = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    # Train
    clf.fit(X_train, y_train)

    # Evaluate
    preds = clf.predict(X_test)
    print("✅ Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    # Save model
    joblib.dump(clf, OUT)
    print(f"✅ Model saved to {OUT}")

if __name__ == "__main__":
    train()
