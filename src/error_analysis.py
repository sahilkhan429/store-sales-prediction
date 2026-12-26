
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load data
df = pd.read_csv("data/store_sales_features.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Features and target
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

# Chronological split
split_index = int(len(df) * 0.80)

train_data = df.iloc[:split_index]
test_data = df.iloc[split_index:]

X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

# Tune model using training data only
model = RandomForestRegressor(random_state=42)

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 2]
}

search = GridSearchCV(
    model,
    param_grid,
    cv=TimeSeriesSplit(n_splits=5),
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

# Predictions
predictions = best_model.predict(X_test)

# Evaluation metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("--- Evaluation ---")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)

# Build error analysis table
results = pd.DataFrame({
    "date": test_data["date"].values,
    "actual": y_test.values,
    "predicted": predictions
})

results["error"] = (
    results["actual"] - results["predicted"]
)

results["absolute_error"] = (
    results["error"].abs()
)

print("\n--- Prediction Comparison ---")
print(results.head(15).to_string(index=False))

# Largest prediction errors
print("\n--- Largest Errors ---")
print(
    results.nlargest(10, "absolute_error")
    .to_string(index=False)
)

# Plot actual vs predicted
plt.figure(figsize=(12, 5))
plt.plot(results["date"], results["actual"], label="Actual")
plt.plot(results["date"], results["predicted"], label="Predicted")
plt.title("Actual vs Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Residual distribution
plt.figure(figsize=(8, 5))
plt.hist(results["error"], bins=15)
plt.title("Prediction Error Distribution")
plt.xlabel("Actual - Predicted")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()