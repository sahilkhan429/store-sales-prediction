
import pandas as pd
import joblib

from pathlib import Path
from src.prediction_logger import log_prediction, log_error

MODEL_PATH = Path("models/store_sales_model.joblib")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}. "
        "Run python src/model_saving.py first."
    )

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["features"]


def validate_input(data):
    missing = set(features) - set(data.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    data = data[features].copy()

    if data.isnull().any().any():
        raise ValueError("Input contains missing values.")

    for col in features:
        if not pd.api.types.is_numeric_dtype(data[col]):
            raise ValueError(f"{col} must be numeric.")

    if (data["price"] < 0).any():
        raise ValueError("Price cannot be negative.")

    for col in ["promotion", "holiday", "is_weekend"]:
        if not data[col].isin([0, 1]).all():
            raise ValueError(f"{col} must be 0 or 1.")

    if not data["day_of_week"].between(0, 6).all():
        raise ValueError("day_of_week must be between 0 and 6.")

    if not data["month"].between(1, 12).all():
        raise ValueError("month must be between 1 and 12.")

    if not data["day"].between(1, 31).all():
        raise ValueError("day must be between 1 and 31.")

    return data


def predict_sales(data):
    try:
        validated_data = validate_input(data)

        prediction = model.predict(validated_data)
        prediction = prediction.clip(min=0)

        for value in prediction:
            log_prediction(value)

        return prediction

    except (ValueError, TypeError) as error:
        log_error(error)
        raise