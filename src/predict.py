import joblib
import pandas as pd


def test_predictions():

    # Load trained model
    model = joblib.load("outputs/model.pkl")

    print("Model Loaded Successfully!\n")

    columns = [
        'TV',
        'Radio',
        'Newspaper'
    ]

    # Sample Test Cases
    test_cases = [
        [230.1, 37.8, 69.2],
        [44.5, 39.3, 45.1],
        [17.2, 45.9, 69.3]
    ]

    for i, case in enumerate(test_cases):

        sample_df = pd.DataFrame(
            [case],
            columns=columns
        )

        prediction = model.predict(sample_df)[0]

        print(
            f"Prediction {i+1} Expected Sales: "
            f"{prediction:.2f}"
        )