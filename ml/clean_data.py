# clean_data.py — data cleaning and exploration
import pandas as pd
import numpy as np

df = pd.read_csv('data/raw/Salary.csv')
print(f'Raw dataset: {df.shape[0]} rows, {df.shape[1]} columns')
print(df.dtypes)
print(df.isnull().sum())

# Drop nulls and duplicates
df = df.dropna().drop_duplicates()

# Filter to realistic salary range
df = df[(df['Salary'] > 20000) & (df['Salary'] < 500000)]

# Encode categoricals
df['Years of Experience'] = df['Years of Experience'].map(
    {'EN': 0, 'MI': 1, 'SE': 2, 'EX': 3}
)
df['gender_encoded'] = df['Gender'].map({'Male': 0, 'Female': 1})

df.to_csv('data/processed/clean_salary_data.csv', index=False)
print(f'Cleaned: {df.shape[0]} rows saved')