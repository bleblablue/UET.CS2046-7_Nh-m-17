"""Train the two-level Stacking model and save every inference component."""

from __future__ import annotations

import joblib
import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.model_factory import build_amnn
from training.common import FEATURE_COLUMNS, MODELS_DIR, load_prepared_train_test, print_metrics

RANDOM_STATE = 42


def base_probabilities(x_train, y_train, x_valid):
    """Fit RF/SVM/AMNN on one fold and return P(class=1) in fixed order."""
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype("float32")
    x_valid_scaled = scaler.transform(x_valid).astype("float32")

    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(x_train_scaled, y_train)
    rf_prob = rf.predict_proba(x_valid_scaled)[:, 1]

    svm = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE,
    )
    svm.fit(x_train_scaled, y_train)
    svm_prob = svm.predict_proba(x_valid_scaled)[:, 1]

    tf.keras.backend.clear_session()
    amnn = build_amnn(n_features=len(FEATURE_COLUMNS))
    amnn.fit(x_train_scaled, y_train.to_numpy(), epochs=100, batch_size=32, verbose=0)
    amnn_prob = amnn.predict(x_valid_scaled, verbose=0).ravel()

    del amnn
    return np.column_stack([rf_prob, svm_prob, amnn_prob])


def main() -> None:
    x_train, y_train, x_test, y_test = load_prepared_train_test()

    if y_train.value_counts().min() < 5:
        raise ValueError("Cần ít nhất 5 mẫu ở mỗi lớp để chạy StratifiedKFold(5).")

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    meta_train = np.zeros((len(x_train), 3), dtype="float64")

    for fold_number, (fit_idx, valid_idx) in enumerate(folds.split(x_train, y_train), start=1):
        print(f"\n===== STACKING FOLD {fold_number}/5 =====", flush=True)
        x_fit = x_train.iloc[fit_idx]
        y_fit = y_train.iloc[fit_idx]
        x_valid = x_train.iloc[valid_idx]

        meta_train[valid_idx] = base_probabilities(x_fit, y_fit, x_valid)

    meta_model = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
    meta_model.fit(meta_train, y_train)

    # Refit tầng 1 trên toàn bộ train để phục vụ dự đoán dữ liệu mới.
    final_scaler = StandardScaler()
    x_train_scaled = final_scaler.fit_transform(x_train).astype("float32")
    x_test_scaled = final_scaler.transform(x_test).astype("float32")

    final_rf = RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
    )
    final_rf.fit(x_train_scaled, y_train)

    final_svm = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE,
    )
    final_svm.fit(x_train_scaled, y_train)

    tf.keras.backend.clear_session()
    final_amnn = build_amnn(n_features=len(FEATURE_COLUMNS))
    final_amnn.fit(x_train_scaled, y_train.to_numpy(), epochs=100, batch_size=32, verbose=2)

    meta_test = np.column_stack(
        [
            final_rf.predict_proba(x_test_scaled)[:, 1],
            final_svm.predict_proba(x_test_scaled)[:, 1],
            final_amnn.predict(x_test_scaled, verbose=0).ravel(),
        ]
    )
    test_probabilities = meta_model.predict_proba(meta_test)[:, 1]
    test_predictions = (test_probabilities >= 0.5).astype(int)
    print_metrics("STACKING", y_test, test_predictions)

    joblib.dump(meta_model, MODELS_DIR / "stacking_meta.joblib")
    joblib.dump(final_scaler, MODELS_DIR / "stacking_scaler.joblib")
    joblib.dump(final_rf, MODELS_DIR / "stacking_rf.joblib")
    joblib.dump(final_svm, MODELS_DIR / "stacking_svm.joblib")
    final_amnn.save(MODELS_DIR / "stacking_amnn.keras")

    print("\nĐã lưu đầy đủ các thành phần của Stacking.")


if __name__ == "__main__":
    main()
