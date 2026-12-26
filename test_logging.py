
import pandas as pd

from src.predict import predict_sales

data = pd.DataFrame([{
    "price": 100,
    "promotion": 1,
    "holiday": 0,
    "day_of_week": 5,
    "month": 12,
    "day": 27,
    "is_weekend": 1,
    "previous_day_sales": 65,
    "sales_7day_avg": 60
}])

result = predict_sales(data)

print("Prediction:", result[0])
