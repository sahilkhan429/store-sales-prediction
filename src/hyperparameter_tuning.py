
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/store_sales_features.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Features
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

# Chronological train/test split
split_index = int(len(df) * 0.80)

train_data = df.iloc[:split_index]
test_data = df.iloc[split_index:]

X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

# Base model
model = RandomForestRegressor(random_state=42)

# Hyperparameter search space
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

# Time-aware cross-validation
time_cv = TimeSeriesSplit(n_splits=5)

# Grid Search
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=time_cv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

# Fit on training data only
grid_search.fit(X_train, y_train)

# Best model
best_model = grid_search.best_estimator_

# Test evaluation
predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-validation MAE:")
print(-grid_search.best_score_)

print("\nFinal Test Results:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)
