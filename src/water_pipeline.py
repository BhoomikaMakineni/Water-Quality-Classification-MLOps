
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)


def load_data(path="data/water_quality.csv"):
    data = pd.read_csv(path)
    data = data.drop_duplicates()
    return data


def preprocess_data(data):
    X = data.drop("water_quality", axis=1)
    y = data["water_quality"]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    return X_train, X_test, y_train, y_test, preprocessor, encoder


def train_models(X_train, y_train, preprocessor):
    models = {
        "Logistic Regression": Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", LogisticRegression(
                random_state=42, max_iter=1000
            ))
        ]),
        "Random Forest": Pipeline([
            ("preprocessing", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])),
            ("classifier", RandomForestClassifier(
                n_estimators=100, random_state=42
            ))
        ])
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models


def evaluate_models(models, X_test, y_test):
    results = {}

    for name, model in models.items():
        predictions = model.predict(X_test)

        results[name] = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions),
            "Recall": recall_score(y_test, predictions),
            "F1-score": f1_score(y_test, predictions)
        }

    return results


def run_pipeline(data_path="data/water_quality.csv",
                 save_artifacts=True):

    print("1. Loading dataset...")
    data = load_data(data_path)

    print("2. Preprocessing dataset...")
    X_train, X_test, y_train, y_test, preprocessor, encoder = (
        preprocess_data(data)
    )

    print("3. Training models...")
    models = train_models(X_train, y_train, preprocessor)

    print("4. Evaluating models...")
    results = evaluate_models(models, X_test, y_test)

    for name, metrics in results.items():
        print("\\n", name)
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    best_name = max(
        results,
        key=lambda name: results[name]["F1-score"]
    )
    best_model = models[best_name]

    print("\\nBest model:", best_name)

    if save_artifacts:
        os.makedirs("models", exist_ok=True)
        joblib.dump(
            best_model,
            "models/water_quality_model.joblib"
        )
        joblib.dump(
            encoder,
            "models/label_encoder.joblib"
        )
        print("Model artifacts saved successfully.")

    return results, best_model, encoder


if __name__ == "__main__":
    run_pipeline()
