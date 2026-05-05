# predict.py — standalone prediction script

import pickle
import pandas as pd

# Load trained model
with open('../ml/models/salary_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Sample input data
sample = pd.DataFrame([{
    "Age": 30,
    "Gender": "Male",
    "Education Level": 1,
    "Job Title": "Data Scientist",
    "Years of Experience": 5
}])

# Predict salary
prediction = model.predict(sample)[0]

print("\nPredicted Salary")
print("-" * 30)
print(f"${prediction:,.2f}")