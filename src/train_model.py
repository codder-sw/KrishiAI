"""
train_model.py
---------------
Trains multiple candidate models, compares them on accuracy / precision /
recall / F1, and saves the best-performing model + supporting artifacts
(scaler, label encoder, comparison report) for use by the rest of the app.
"""

import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from xgboost import XGBClassifier

from preprocessing import load_and_clean, prepare_train_test, FEATURES

DATA_PATH = "../data/crop_data.csv"
MODELS_DIR = "../models"


def get_candidate_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=300, use_label_encoder=False,
            eval_metric="mlogloss", random_state=42
        ),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }


def main():
    df = load_and_clean(DATA_PATH)
    data = prepare_train_test(df)

    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    label_encoder = data["label_encoder"]

    models = get_candidate_models()
    results = []
    trained_models = {}

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="weighted", zero_division=0)
        rec = recall_score(y_test, preds, average="weighted", zero_division=0)
        f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

        results.append({
            "model": name, "accuracy": round(acc, 4),
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)
        })
        trained_models[name] = model

        print(f"{name:<15} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

    results_df = pd.DataFrame(results).sort_values("f1", ascending=False)
    print("\n" + "-" * 60)
    print("RANKED RESULTS (by F1 score)")
    print("-" * 60)
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_name]
    best_preds = best_model.predict(X_test)

    print(f"\nBest model: {best_name}")
    print("\nClassification report (best model):")
    report = classification_report(
        y_test, best_preds, target_names=label_encoder.classes_, zero_division=0
    )
    print(report)

    # Save artifacts
    joblib.dump(best_model, f"{MODELS_DIR}/crop_model.pkl")
    joblib.dump(data["scaler"], f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(label_encoder, f"{MODELS_DIR}/label_encoder.pkl")

    with open(f"{MODELS_DIR}/model_comparison.json", "w") as f:
        json.dump({
            "results": results_df.to_dict(orient="records"),
            "best_model": best_name,
            "feature_order": FEATURES,
        }, f, indent=2)

    with open(f"{MODELS_DIR}/classification_report.txt", "w") as f:
        f.write(f"Best model: {best_name}\n\n")
        f.write(report)

    cm = confusion_matrix(y_test, best_preds)
    pd.DataFrame(
        cm, index=label_encoder.classes_, columns=label_encoder.classes_
    ).to_csv(f"{MODELS_DIR}/confusion_matrix.csv")

    print(f"\nSaved model artifacts to {MODELS_DIR}/")
    return results_df, best_name


if __name__ == "__main__":
    main()
