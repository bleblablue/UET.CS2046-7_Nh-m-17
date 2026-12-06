"""Train and save Logistic Regression for the GluCare website."""

from __future__ import annotations

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from training.common import MODELS_DIR, load_prepared_train_test, print_metrics


def main() -> None:
    x_train, y_train, x_test, y_test = load_prepared_train_test()

    # Lưu cả scaler và classifier trong cùng Pipeline để predict() luôn dùng
    # đúng phép chuẩn hóa đã fit từ train.csv.
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print_metrics("LOGISTIC REGRESSION (WEB)", y_test, predictions)

    output_path = MODELS_DIR / "logistic_regression.joblib"
    joblib.dump(model, output_path)
    print(f"\nĐã lưu model: {output_path}")


if __name__ == "__main__":
    main()
