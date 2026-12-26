
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/store_sales_features.csv")

df["date"] = pd.to_datetime(df["date"])

# Sort chronologically
df = df.sort_values("date").reset_index(drop=True)

# Define features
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

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)

# Display results
print("Model Training Completed!")

print("\nMAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Compare actual and predicted values
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": predictions.round(2)
})

print("\nPrediction Results:")
print(results.head(10))
