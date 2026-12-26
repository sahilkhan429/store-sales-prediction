
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# Project paths
DATA_PATH = Path("data/store_sales_features.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "store_sales_model.joblib"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Select features
features = [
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

target = "units_sold"

X = df[features]
y = df[target]

# Chronological train-test split
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

# Model
model = RandomForestRegressor(random_state=42)

# Hyperparameter options
params = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 2]
}

# Time-series cross-validation
tscv = TimeSeriesSplit(n_splits=5)

search = GridSearchCV(
    estimator=model,
    param_grid=params,
    cv=tscv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

# Train using training data only
search.fit(X_train, y_train)

best_model = search.best_estimator_

# Create models folder if it does not exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Save model and its required information
model_bundle = {
    "model": best_model,
    "features": features,
    "target": target
}

joblib.dump(model_bundle, MODEL_PATH)

print("Model saved successfully!")
print("Model path:", MODEL_PATH)
print("Best parameters:", search.best_params_)
