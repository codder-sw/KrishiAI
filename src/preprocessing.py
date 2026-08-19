"""
preprocessing.py
-----------------
Data cleaning + preparation pipeline:
CSV -> missing value check -> duplicate removal -> outlier notes ->
train/test split -> feature scaling -> encoded labels
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    n_before = len(df)
    missing = df.isnull().sum().sum()
    df = df.dropna()

    dupes = df.duplicated().sum()
    df = df.drop_duplicates()

    print(f"Loaded {n_before} rows")
    print(f"Missing values found & dropped: {missing}")
    print(f"Duplicate rows found & dropped: {dupes}")
    print(f"Rows after cleaning: {len(df)}")

    # Simple outlier flagging (IQR method) -- reported, not auto-removed,
    # since agronomic extremes can be legitimate.
    outlier_report = {}
    for col in FEATURES:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if n_outliers > 0:
            outlier_report[col] = int(n_outliers)
    if outlier_report:
        print(f"Potential outliers (IQR method, not removed): {outlier_report}")

    return df.reset_index(drop=True)


def prepare_train_test(df: pd.DataFrame, test_size=0.2, random_state=42):
    X = df[FEATURES].copy()
    y_raw = df[TARGET].copy()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "scaler": scaler,
        "label_encoder": label_encoder,
    }


if __name__ == "__main__":
    df = load_and_clean("../data/crop_data.csv")
    data = prepare_train_test(df)
    print(f"\nTrain size: {data['X_train'].shape}, Test size: {data['X_test'].shape}")
    print(f"Classes: {list(data['label_encoder'].classes_)}")
