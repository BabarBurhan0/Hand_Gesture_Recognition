import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def load_dataset(dataset_path="dataset"):
    """Load all CSVs from dataset folder and combine into a single DataFrame."""
    data = []
    for file in os.listdir(dataset_path):
        if file.endswith(".csv"):
            file_path = os.path.join(dataset_path, file)
            df = pd.read_csv(file_path)
            data.append(df)

    if not data:
        print("❌ No CSV files found in dataset folder. Please collect data first.")
        sys.exit(1)

    df = pd.concat(data, ignore_index=True)

    # Auto-detect label column
    if "label" in df.columns:
        y = df["label"]
        X = df.drop(columns=["label"])
    else:
        if df.dtypes.iloc[0] == "object":
            y = df.iloc[:, 0]
            X = df.iloc[:, 1:]
        elif df.dtypes.iloc[-1] == "object":
            y = df.iloc[:, -1]
            X = df.iloc[:, :-1]
        else:
            print("❌ Could not find a non-numeric label column. Ensure your CSV has a label.")
            sys.exit(1)

    # ✅ Force labels to string (fixes float/string error)
    y = y.astype(str)

    return X, y


def train_and_evaluate(X, y):
    """Train RandomForest model and evaluate performance."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🛠 Training model...")
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    print("📊 Evaluating model...")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    print(f"✅ Accuracy: {accuracy_score(y_test, y_pred):.2f}")

    return model


def main():
    print("📥 Loading dataset...")
    X, y = load_dataset()

    print(f"✅ Samples: {len(y)} | Classes: {sorted(y.unique().tolist())}")

    model = train_and_evaluate(X, y)

    # Save trained model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/gesture_model.pkl")
    print("💾 Model saved to models/gesture_model.pkl")


if __name__ == "__main__":
    main()
