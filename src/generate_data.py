
import pandas as pd
import numpy as np

# Reproducible random data
np.random.seed(42)

# Generate 365 days of sales data
dates = pd.date_range(
    start="2025-01-01",
    periods=365,
    freq="D"
)

df = pd.DataFrame({
    "date": dates,
    "price": np.random.randint(50, 201, 365),
    "promotion": np.random.choice([0, 1], 365),
    "holiday": np.random.choice([0, 1], 365)
})

# Create sales patterns
day_effect = df["date"].dt.day_of_week.map({
    0: -3,
    1: -2,
    2: 0,
    3: 1,
    4: 3,
    5: 8,
    6: 6
})

# Generate target variable
noise = np.random.normal(0, 4, 365)

df["units_sold"] = (
    50
    - (df["price"] * 0.15)
    + (df["promotion"] * 12)
    + (df["holiday"] * 8)
    + day_effect
    + noise
)

# Sales cannot be negative
df["units_sold"] = (
    df["units_sold"].clip(lower=0).round().astype(int)
)

# Save CSV
df.to_csv("data/store_sales.csv", index=False)

print("Dataset created successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nDataset information:")
print(df.info())
