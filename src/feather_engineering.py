
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/store_sales_cleaned.csv")

# Convert date
df["date"] = pd.to_datetime(df["date"])

# Sort chronologically
df = df.sort_values("date").reset_index(drop=True)

# Extract date features
df["day_of_week"] = df["date"].dt.day_of_week
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

# Weekend feature
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# Historical sales features
df["previous_day_sales"] = (
    df["units_sold"].shift(1)
)

df["sales_7day_avg"] = (
    df["units_sold"].shift(1)
    .rolling(window=7)
    .mean()
)

# Analysis-only revenue feature
df["estimated_revenue"] = (
    df["price"] * df["units_sold"]
)

# Remove rows without sufficient historical data
df = df.dropna().reset_index(drop=True)

# Save engineered dataset
df.to_csv(
    "data/store_sales_features.csv",
    index=False
)

print("Feature engineering completed!")

print("\nDataset shape:")
print(df.shape)

print("\nNew features:")
print(df.head(10))

print("\nColumns:")
print(df.columns.tolist())
