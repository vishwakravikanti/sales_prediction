from src.train_model import train_model
from src.predict import test_predictions

print("=" * 60)
print(" SALES PREDICTION USING PYTHON ")
print("=" * 60)

print("\nTraining Sales Prediction Model...\n")

train_model()

print("\nRunning Sample Predictions...\n")

test_predictions()

print("\nProject Completed Successfully!")