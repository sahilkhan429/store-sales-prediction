
import pandas as pd

# Load feature dataset
df = pd.read_csv("data/store_sales_features.csv")

# Convert date
df["date"] = pd.to_datetime(df["date"])

# Sort by date
df = df.sort_values("date").reset_index(drop=True)

# Calculate split point
split_index = int(len(df) * 0.80)

# Split chronologically
train_data = df.iloc[:split_index].copy()
test_data = df.iloc[split_index:].copy()

# Separate features and target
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

X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

# Display results
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining date range:")
print(train_data["date"].min(), "to", train_data["date"].max())

print("\nTesting date range:")
print(test_data["date"].min(), "to", test_data["date"].max())

print("\nTraining features shape:", X_train.shape)
print("Testing features shape:", X_test.shape)

print("\nTraining target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)
