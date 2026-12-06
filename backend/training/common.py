"""Shared paths, feature names, and evaluation helpers for training scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_DIR / "data"
MODELS_DIR = BACKEND_DIR / "models"

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
ALL_COLUMNS = FEATURE_COLUMNS + ["Outcome"]


def load_prepared_train_test():
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Không tìm thấy backend/data/train.csv hoặc backend/data/test.csv. "
            "Hãy kiểm tra dữ liệu đã được copy vào backend/data chưa."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    missing_train = set(ALL_COLUMNS) - set(train_df.columns)
    missing_test = set(ALL_COLUMNS) - set(test_df.columns)
    if missing_train or missing_test:
        raise ValueError(
            f"Thiếu cột dữ liệu. train thiếu {sorted(missing_train)}, "
            f"test thiếu {sorted(missing_test)}"
        )

    x_train = train_df[FEATURE_COLUMNS].astype(float)
    y_train = train_df["Outcome"].astype(int)
    x_test = test_df[FEATURE_COLUMNS].astype(float)
    y_test = test_df["Outcome"].astype(int)

    if not np.isfinite(x_train.to_numpy()).all() or not np.isfinite(x_test.to_numpy()).all():
        raise ValueError("train.csv hoặc test.csv còn giá trị NaN/vô hạn.")
    if not y_train.isin([0, 1]).all() or not y_test.isin([0, 1]).all():
        raise ValueError("Outcome chỉ được chứa nhãn 0 hoặc 1.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return x_train, y_train, x_test, y_test


def print_metrics(name: str, y_true, y_pred) -> None:
    print(f"\n===== {name} =====")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.4f}")
