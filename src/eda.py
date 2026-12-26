
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/store_sales.csv")

df["date"] = pd.to_datetime(df["date"])

# Dataset overview
print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Data Types ---")
print(df.dtypes)

# Statistical summary
print("\n--- Statistical Summary ---")
print(df.describe())

# Missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# Duplicate rows
print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

# Average sales
print("\n--- Average Sales ---")
print(df["units_sold"].mean())

# Promotion analysis
print("\n--- Sales by Promotion ---")
print(df.groupby("promotion")["units_sold"].mean())

# Holiday analysis
print("\n--- Sales by Holiday ---")
print(df.groupby("holiday")["units_sold"].mean())

# Sales over time
plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["units_sold"])
plt.title("Daily Store Sales")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Sales distribution
plt.figure(figsize=(8, 5))
plt.hist(df["units_sold"], bins=20)
plt.title("Sales Distribution")
plt.xlabel("Units Sold")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Price vs sales
plt.figure(figsize=(8, 5))
plt.scatter(df["price"], df["units_sold"])
plt.title("Price vs Units Sold")
plt.xlabel("Price")
plt.ylabel("Units Sold")
plt.tight_layout()
plt.show()
