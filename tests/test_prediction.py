
import pandas as pd
import pytest

from src.predict import validate_input, predict_sales, features


def valid_data():
    return pd.DataFrame([{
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


def test_valid_input():
    data = valid_data()

    result = validate_input(data)

    assert list(result.columns) == features


def test_negative_price():
    data = valid_data()
    data.loc[0, "price"] = -100

    with pytest.raises(ValueError):
        validate_input(data)


def test_invalid_promotion():
    data = valid_data()
    data.loc[0, "promotion"] = 5

    with pytest.raises(ValueError):
        validate_input(data)


def test_missing_feature():
    data = valid_data()
    data = data.drop(columns=["price"])

    with pytest.raises(ValueError):
        validate_input(data)


def test_prediction_output():
    data = valid_data()

    result = predict_sales(data)

    assert len(result) == 1
    assert result[0] >= 0
