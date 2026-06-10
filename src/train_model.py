import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.preprocess import preprocess_data


def train_model():

    # Load Dataset
    df = pd.read_csv("data/advertising.csv")

    print("Dataset Loaded Successfully!\n")

    # Preprocess Dataset
    df = preprocess_data(df)

    # Features and Target
    X = df[['TV', 'Radio', 'Newspaper']]

    y = df['Sales']

    # Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Create Model
    model = LinearRegression()

    # Train Model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = mse ** 0.5

    r2 = r2_score(y_test, predictions)

    print(f"MAE  : {mae:.2f}")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R2 Score : {r2:.2f}\n")

    # Save Model
    joblib.dump(model, "outputs/model.pkl")

    print("Model Saved Successfully!\n")

    # Sales Distribution Plot
    plt.figure(figsize=(8, 5))

    sns.histplot(df['Sales'], bins=20)

    plt.title("Sales Distribution")

    plt.xlabel("Sales")

    plt.savefig(
        "outputs/sales_distribution.png"
    )

    plt.close()

    print("Sales Distribution Plot Saved!\n")

    # Feature Importance
    coefficients = model.coef_

    feature_df = pd.DataFrame({
        'Feature': ['TV', 'Radio', 'Newspaper'],
        'Importance': coefficients
    })

    plt.figure(figsize=(8, 5))

    sns.barplot(
        x='Importance',
        y='Feature',
        data=feature_df
    )

    plt.title("Feature Importance")

    plt.savefig(
        "outputs/feature_importance.png"
    )

    plt.close()

    print("Feature Importance Plot Saved!\n")

    # Actual vs Predicted Plot
    plt.figure(figsize=(8, 5))

    plt.scatter(y_test, predictions)

    plt.xlabel("Actual Sales")

    plt.ylabel("Predicted Sales")

    plt.title("Actual vs Predicted Sales")

    plt.savefig(
        "outputs/actual_vs_predicted.png"
    )

    plt.close()

    print("Actual vs Predicted Plot Saved!")