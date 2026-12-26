
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


# Project paths
DATA_PATH = Path("data/store_sales_features.csv")
MODEL_PATH = Path("models/store_sales_model.pkl")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# Load feature-engineered dataset
df = pd.read_csv(DATA_PATH, parse_dates=["date"])


# Select features and target
feature_columns = [
    "price",
    "promotion",
    "holiday",
    "day_of_week",
    "month",
    "day",
    "is_weekend",
    "previous_day_sales",
    "sales_7day_avg"
]

X = df[feature_columns]
y = df["units_sold"]


# Chronological 80/20 split
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]


# Model and hyperparameter tuning
model = RandomForestRegressor(random_state=42)

parameters = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 2]
}

time_cv = TimeSeriesSplit(n_splits=5)

search = GridSearchCV(
    estimator=model,
    param_grid=parameters,
    cv=time_cv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

search.fit(X_train, y_train)

best_model = search.best_estimator_


# Save model and required metadata together
artifact = {
    "model": best_model,
    "feature_columns": feature_columns,
    "target_column": "units_sold",
    "best_parameters": search.best_params_
}

joblib.dump(artifact, MODEL_PATH)

print("Model saved successfully!")
print("File:", MODEL_PATH)
print("Best parameters:", search.best_params_)
