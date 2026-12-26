
import pandas as pd

# Load dataset
df = pd.read_csv("data/store_sales.csv")

# Convert date to datetime
df["date"] = pd.to_datetime(df["date"])

# Display initial information
print("--- Initial Dataset ---")
print(df.shape)

# Check missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# Check duplicate rows
print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Check invalid values
print("\n--- Invalid Values ---")
print("Negative prices:", (df["price"] < 0).sum())
print("Negative sales:", (df["units_sold"] < 0).sum())

# Check invalid binary values
print(
    "Invalid promotion values:",
    (~df["promotion"].isin([0, 1])).sum()
)

print(
    "Invalid holiday values:",
    (~df["holiday"].isin([0, 1])).sum()
)

# Sort by date
df = df.sort_values("date").reset_index(drop=True)

# Check missing values again
print("\n--- Final Missing Values ---")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("data/store_sales_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("Final shape:", df.shape)
