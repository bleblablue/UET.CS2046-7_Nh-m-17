"""Load saved ML artifacts once and run predictions for GluCare."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from app.model_factory import ProductInteraction  # registers the Keras custom layer

logger = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parents[1]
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

MODEL_NAMES = {
    "amnn": "AMNN",
    "svm": "SVM",
    "random_forest": "Random Forest",
    "stacking": "Stacking",
    "logistic_regression": "Logistic Regression",
    "amnn_smote": "AMNN + SMOTE",
    "logistic_regression_smote": "Logistic Regression + SMOTE",
    "random_forest_smote": "Random Forest + SMOTE",
    "svm_smote": "SVM + SMOTE",
    "hard_voting": "Hard Voting",
    "soft_voting": "Soft Voting",
}

JOBLIB_ARTIFACTS = {
    "svm": ["svm.joblib"],
    "random_forest": ["random_forest.joblib"],
    "logistic_regression": ["logistic_regression.joblib"],
    "logistic_regression_smote": ["logistic_regression_smote.joblib"],
    "random_forest_smote": ["random_forest_smote.joblib"],
    "svm_smote": ["svm_smote.joblib"],
    "hard_voting": ["hard_voting.joblib"],
    "soft_voting": ["soft_voting.joblib"],
}


class ModelNotReadyError(RuntimeError):
    pass


class Predictor:
    def __init__(self) -> None:
        self.artifacts: dict[str, Any] = {}
        self.errors: dict[str, str] = {}

    def _load_joblib(self, key: str, filename: str) -> None:
        path = MODELS_DIR / filename
        if not path.is_file():
            self.errors[key] = f"Thiếu artifact {filename}. Hãy chạy lệnh huấn luyện."
            return
        try:
            self.artifacts[key] = joblib.load(path)
            self.errors.pop(key, None)
        except Exception as exc:  # keep API alive and report this model unavailable
            logger.exception("Cannot load model artifact %s", path)
            self.errors[key] = f"Không nạp được {filename}: {type(exc).__name__}"

    def _load_keras(self, key: str, filename: str) -> None:
        path = MODELS_DIR / filename
        if not path.is_file():
            self.errors[key] = f"Thiếu artifact {filename}. Hãy chạy lệnh huấn luyện."
            return
        try:
            self.artifacts[key] = tf.keras.models.load_model(
                path,
                custom_objects={"ProductInteraction": ProductInteraction},
                compile=False,
            )
            self.errors.pop(key, None)
        except Exception as exc:
            logger.exception("Cannot load Keras artifact %s", path)
            self.errors[key] = f"Không nạp được {filename}: {type(exc).__name__}"

    def load_all(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.artifacts.clear()
        self.errors.clear()

        for model_id, filenames in JOBLIB_ARTIFACTS.items():
            self._load_joblib(model_id, filenames[0])

        # AMNN needs its Keras model and its already-fitted StandardScaler.
        self._load_keras("amnn", "amnn.keras")
        self._load_joblib("amnn_scaler", "amnn_scaler.joblib")
        if "amnn" in self.artifacts and "amnn_scaler" in self.artifacts:
            self.errors.pop("amnn", None)
        else:
            self.errors["amnn"] = "Thiếu model AMNN hoặc scaler AMNN."

        # AMNN + SMOTE uses the prepared train/test files and a saved scaler.
        self._load_keras("amnn_smote", "amnn_smote.keras")
        self._load_joblib("amnn_smote_scaler", "amnn_smote_scaler.joblib")
        if "amnn_smote" in self.artifacts and "amnn_smote_scaler" in self.artifacts:
            self.errors.pop("amnn_smote", None)
        else:
            self.errors["amnn_smote"] = "Thiếu model AMNN_SMOTE hoặc scaler tương ứng."

        stacking_files = {
            "stacking_meta": "stacking_meta.joblib",
            "stacking_scaler": "stacking_scaler.joblib",
            "stacking_rf": "stacking_rf.joblib",
            "stacking_svm": "stacking_svm.joblib",
        }
        for key, filename in stacking_files.items():
            self._load_joblib(key, filename)
        self._load_keras("stacking_amnn", "stacking_amnn.keras")

        required_stacking = [
            "stacking_meta",
            "stacking_scaler",
            "stacking_rf",
            "stacking_svm",
            "stacking_amnn",
        ]
        if all(key in self.artifacts for key in required_stacking):
            self.errors.pop("stacking", None)
        else:
            self.errors["stacking"] = "Thiếu một hoặc nhiều artifact của Stacking."

        for model_id, keys in {
            "amnn": ["amnn", "amnn_scaler"],
            "amnn_smote": ["amnn_smote", "amnn_smote_scaler"],
        }.items():
            if not all(key in self.artifacts for key in keys):
                self.errors.setdefault(model_id, "Model chưa sẵn sàng.")

    def model_status(self) -> list[dict[str, Any]]:
        rows = []
        for model_id, display_name in MODEL_NAMES.items():
            ready = model_id not in self.errors
            rows.append(
                {
                    "id": model_id,
                    "name": display_name,
                    "available": ready,
                    "reason": None if ready else self.errors.get(model_id, "Chưa sẵn sàng"),
                }
            )
        return rows

    @property
    def ready_count(self) -> int:
        return sum(row["available"] for row in self.model_status())

    def _probability(self, estimator, frame: pd.DataFrame) -> float | None:
        if not hasattr(estimator, "predict_proba"):
            return None
        probabilities = estimator.predict_proba(frame)[0]
        classes = list(getattr(estimator, "classes_", [0, 1]))
        if 1 not in classes:
            return 0.0
        return float(probabilities[classes.index(1)])

    def _predict_one(self, model_id: str, features: dict[str, float]) -> dict[str, Any]:
        if model_id not in MODEL_NAMES:
            raise ValueError(f"Model không hợp lệ: {model_id}")
        if model_id in self.errors:
            raise ModelNotReadyError(self.errors[model_id])

        frame = pd.DataFrame([features], columns=FEATURE_COLUMNS, dtype="float64")

        if model_id in JOBLIB_ARTIFACTS:
            estimator = self.artifacts[model_id]
            prediction = int(estimator.predict(frame)[0])
            probability = self._probability(estimator, frame)

        elif model_id == "amnn":
            scaler = self.artifacts["amnn_scaler"]
            model = self.artifacts["amnn"]
            scaled = scaler.transform(frame).astype("float32")
            probability = float(model.predict(scaled, verbose=0).ravel()[0])
            prediction = int(probability >= 0.5)

        elif model_id == "amnn_smote":
            scaler = self.artifacts["amnn_smote_scaler"]
            model = self.artifacts["amnn_smote"]
            scaled = scaler.transform(frame).astype("float32")
            probability = float(model.predict(scaled, verbose=0).ravel()[0])
            prediction = int(probability >= 0.5)

        elif model_id == "stacking":
            scaler = self.artifacts["stacking_scaler"]
            scaled = scaler.transform(frame).astype("float32")
            meta_features = np.column_stack(
                [
                    self.artifacts["stacking_rf"].predict_proba(scaled)[:, 1],
                    self.artifacts["stacking_svm"].predict_proba(scaled)[:, 1],
                    self.artifacts["stacking_amnn"].predict(scaled, verbose=0).ravel(),
                ]
            )
            meta_model = self.artifacts["stacking_meta"]
            probabilities = meta_model.predict_proba(meta_features)[0]
            probability = float(probabilities[list(meta_model.classes_).index(1)])
            prediction = int(probability >= 0.5)

        else:
            raise ModelNotReadyError(f"Model {model_id} chưa được cấu hình.")

        return {
            "model": model_id,
            "model_name": MODEL_NAMES[model_id],
            "prediction": prediction,
            "label": "Outcome = 1" if prediction == 1 else "Outcome = 0",
            "probability": probability,
        }

    def predict(self, model_id: str, features: dict[str, float]) -> dict[str, Any]:
        if model_id == "all":
            results = []
            for current_id in MODEL_NAMES:
                try:
                    results.append(self._predict_one(current_id, features))
                except Exception as exc:
                    logger.exception("Prediction failed for %s", current_id)
                    results.append(
                        {
                            "model": current_id,
                            "model_name": MODEL_NAMES[current_id],
                            "prediction": None,
                            "label": None,
                            "probability": None,
                            "error": str(exc) if isinstance(exc, ModelNotReadyError) else "Lỗi khi chạy model",
                        }
                    )
            return {
                "model": "all",
                "results": results,
                "success_count": sum(item["prediction"] in (0, 1) for item in results),
                "total": len(results),
            }

        return self._predict_one(model_id, features)
