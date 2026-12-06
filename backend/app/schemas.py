"""Validation schemas for the GluCare prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ModelId = Literal[
    "amnn",
    "svm",
    "random_forest",
    "stacking",
    "logistic_regression",
    "amnn_smote",
    "logistic_regression_smote",
    "random_forest_smote",
    "svm_smote",
    "hard_voting",
    "soft_voting",
    "all",
]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Pregnancies: float = Field(ge=0, allow_inf_nan=False)
    Glucose: float = Field(ge=0, allow_inf_nan=False)
    BloodPressure: float = Field(ge=0, allow_inf_nan=False)
    SkinThickness: float = Field(ge=0, allow_inf_nan=False)
    Insulin: float = Field(ge=0, allow_inf_nan=False)
    BMI: float = Field(ge=0, allow_inf_nan=False)
    DiabetesPedigreeFunction: float = Field(ge=0, allow_inf_nan=False)
    Age: float = Field(ge=0, allow_inf_nan=False)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelId = "logistic_regression"
    features: Features
