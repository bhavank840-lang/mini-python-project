\
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "Crop_recommendation.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "crop_model.pkl"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"


def main():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Place Crop_recommendation.csv inside the dataset folder."
        )

    data = pd.read_csv(DATASET_PATH)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required column(s): "
            + ", ".join(missing)
            + f". Expected columns: {', '.join(required)}"
        )

    data = data[required].dropna()
    if data.empty:
        raise ValueError("Dataset has no usable rows after removing missing values.")

    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=FEATURES + [TARGET])

    if data.empty:
        raise ValueError("No valid numeric feature rows remain in the dataset.")

    X = data[FEATURES]
    y = data[TARGET].astype(str)

    if y.nunique() < 2:
        raise ValueError("Training requires at least two different crop labels.")
    if y.value_counts().min() < 2:
        raise ValueError(
            "Each crop label needs at least two rows to use a stratified split."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    print("Training model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, zero_division=0))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
