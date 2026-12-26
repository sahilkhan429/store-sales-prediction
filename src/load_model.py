
import pandas as pd
import joblib

from pathlib import Path


MODEL_PATH = Path("models/store_sales_model.pkl")
DATA_PATH = Path("data/store_sales_features.csv")


# Load saved model artifact
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_columns = artifact["feature_columns"]


# Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=["date"])


# Select one example from the test period
split_index = int(len(df) * 0.8)

sample = df.iloc[[split_index]]

X_sample = sample[feature_columns]


# Make prediction
prediction = model.predict(X_sample)

print("Date:", sample["date"].iloc[0].date())
print("Actual sales:", sample["units_sold"].iloc[0])
print("Predicted sales:", round(prediction[0], 2))
