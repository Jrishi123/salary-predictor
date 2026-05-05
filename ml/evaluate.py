# evaluate.py — model evaluation

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load cleaned dataset
df = pd.read_csv('../data/processed/clean_salary_data.csv')

# Features and target
X = df[[
    'Age',
    'Gender',
    'Education Level',
    'Job Title',
    'Years of Experience'
]]

y = df['Salary']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Load trained model
model = joblib.load('../ml/models/salary_model.pkl')

# Predictions
predictions = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Results
print("\nModel Evaluation Results")
print("-" * 30)

print(f"MAE : {mae:.2f}")
print(f"MSE : {mse:.2f}")
print(f"R2 Score : {r2:.4f}")