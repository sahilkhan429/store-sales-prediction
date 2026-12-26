
import pandas as pd

from src.predict import predict_sales


def get_number(prompt, value_type=float):
    while True:
        try:
            return value_type(input(prompt))
        except ValueError:
            print("Invalid input. Please enter a valid number.")


def main():

    print("=" * 40)
    print("STORE SALES PREDICTION SYSTEM")
    print("=" * 40)

    # Collect user input
    price = get_number("Enter product price: ")

    promotion = get_number(
        "Is promotion active? (0/1): ", int
    )

    holiday = get_number(
        "Is today a holiday? (0/1): ", int
    )

    day_of_week = get_number(
        "Enter day of week (0-6): ", int
    )

    month = get_number("Enter month (1-12): ", int)

    day = get_number("Enter day (1-31): ", int)

    is_weekend = get_number(
        "Is it weekend? (0/1): ", int
    )

    previous_day_sales = get_number(
        "Previous day sales: "
    )

    sales_7day_avg = get_number(
        "Previous 7-day average sales: "
    )

    # Prepare input
    new_data = pd.DataFrame([{
        "price": price,
        "promotion": promotion,
        "holiday": holiday,
        "day_of_week": day_of_week,
        "month": month,
        "day": day,
        "is_weekend": is_weekend,
        "previous_day_sales": previous_day_sales,
        "sales_7day_avg": sales_7day_avg
    }])

    # Generate prediction
    try:
        prediction = predict_sales(new_data)

        print("\n" + "=" * 40)
        print("PREDICTION RESULT")
        print("=" * 40)

        print(
            f"Expected units sold: {prediction[0]:.2f}"
        )

    except (ValueError, TypeError) as error:
        print("\nPrediction failed:", error)


if __name__ == "__main__":
    main()
