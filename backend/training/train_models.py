"""Train and save the ten non-Stacking GluCare model configurations.

Basic models use the prepared train.csv/test.csv already present in backend/data.
The three classical SMOTE models use the raw Pima CSV and reproduce the
KNNImputer -> StandardScaler -> SMOTE training pipeline used by the project's
SMOTE scripts. AMNN_SMOTE follows the current AMNN_SMOTE.py, which uses the
prepared train.csv/test.csv and applies StandardScaler then SMOTE.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.model_factory import build_amnn
from training.common import (
    ALL_COLUMNS,
    DATA_DIR,
    FEATURE_COLUMNS,
    MODELS_DIR,
    load_prepared_train_test,
    print_metrics,
)

RANDOM_STATE = 42


def save_joblib(obj, filename: str) -> None:
    path = MODELS_DIR / filename
    joblib.dump(obj, path)
    print(f"Đã lưu: {path}")


def train_basic_models(x_train, y_train, x_test, y_test) -> None:
    print("\n### 1. Logistic Regression")
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lr.fit(x_train, y_train)
    print_metrics("LOGISTIC REGRESSION", y_test, lr.predict(x_test))
    save_joblib(lr, "logistic_regression.joblib")

    print("\n### 2. Random Forest")
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(x_train, y_train)
    print_metrics("RANDOM FOREST", y_test, rf.predict(x_test))
    save_joblib(rf, "random_forest.joblib")

    print("\n### 3. SVM")
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ]
    )
    svm.fit(x_train, y_train)
    print_metrics("SVM", y_test, svm.predict(x_test))
    save_joblib(svm, "svm.joblib")

    print("\n### 4. Hard Voting")
    hard_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    hard_svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ]
    )
    hard_vote = VotingClassifier(
        estimators=[
            ("LR", hard_lr),
            ("RF", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
            ("SVM", hard_svm),
        ],
        voting="hard",
    )
    hard_vote.fit(x_train, y_train)
    print_metrics("HARD VOTING", y_test, hard_vote.predict(x_test))
    save_joblib(hard_vote, "hard_voting.joblib")

    print("\n### 5. Soft Voting")
    soft_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    soft_svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    probability=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    soft_vote = VotingClassifier(
        estimators=[
            ("LR", soft_lr),
            ("RF", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
            ("SVM", soft_svm),
        ],
        voting="soft",
    )
    soft_vote.fit(x_train, y_train)
    print_metrics("SOFT VOTING", y_test, soft_vote.predict(x_test))
    save_joblib(soft_vote, "soft_voting.joblib")

    print("\n### 6. AMNN")
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype("float32")
    x_test_scaled = scaler.transform(x_test).astype("float32")

    tf.keras.backend.clear_session()
    amnn = build_amnn(n_features=len(FEATURE_COLUMNS))
    amnn.fit(x_train_scaled, y_train.to_numpy(), epochs=100, batch_size=32, verbose=2)
    probabilities = amnn.predict(x_test_scaled, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    print_metrics("AMNN", y_test, predictions)
    amnn.save(MODELS_DIR / "amnn.keras")
    save_joblib(scaler, "amnn_scaler.joblib")


def load_raw_pima_split():
    raw_path = DATA_DIR / "pima-indians-diabetes.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {raw_path}")

    raw = pd.read_csv(raw_path, header=None)
    if raw.shape[1] != len(ALL_COLUMNS):
        raise ValueError(
            f"Pima CSV phải có {len(ALL_COLUMNS)} cột, hiện có {raw.shape[1]} cột. "
            "Kiểm tra file có header hay không."
        )
    raw.columns = ALL_COLUMNS

    zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    raw[zero_as_missing] = raw[zero_as_missing].replace(0, np.nan)

    x = raw[FEATURE_COLUMNS]
    y = raw["Outcome"].astype(int)
    return train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def train_classical_smote_models() -> None:
    print("\n### 7-9. SMOTE + LR/RF/SVM")
    x_train, x_test, y_train, y_test = load_raw_pima_split()

    definitions = [
        (
            "logistic_regression_smote",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        (
            "random_forest_smote",
            RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        ),
        (
            "svm_smote",
            SVC(kernel="rbf", C=1.0, gamma="scale"),
        ),
    ]

    for name, classifier in definitions:
        print(f"\nHuấn luyện {name}...")
        pipeline = ImbPipeline(
            steps=[
                ("imputer", KNNImputer(n_neighbors=10)),
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(x_train, y_train)
        print_metrics(name.upper(), y_test, pipeline.predict(x_test))
        save_joblib(pipeline, f"{name}.joblib")


def train_amnn_smote() -> None:
    print("\n### 10. AMNN + SMOTE")
    x_train, y_train, x_test, y_test = load_prepared_train_test()

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype("float32")
    x_test_scaled = scaler.transform(x_test).astype("float32")

    smote = SMOTE(random_state=RANDOM_STATE)
    x_resampled, y_resampled = smote.fit_resample(x_train_scaled, y_train)

    tf.keras.backend.clear_session()
    model = build_amnn(n_features=len(FEATURE_COLUMNS))
    model.fit(x_resampled, y_resampled, epochs=100, batch_size=32, verbose=2)

    probabilities = model.predict(x_test_scaled, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    print_metrics("AMNN + SMOTE", y_test, predictions)

    model.save(MODELS_DIR / "amnn_smote.keras")
    save_joblib(scaler, "amnn_smote_scaler.joblib")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_test, y_test = load_prepared_train_test()

    train_basic_models(x_train, y_train, x_test, y_test)
    train_classical_smote_models()
    train_amnn_smote()

    print("\nĐã huấn luyện xong 10 cấu hình không gồm Stacking.")
    print("Tiếp tục chạy: python -m training.train_stacking")


if __name__ == "__main__":
    main()
