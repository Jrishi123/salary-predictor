# train.py — train salary predictor with MLflow
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

mlflow.set_tracking_uri('file:./mlruns')
mlflow.set_experiment('salary-predictor')

df = pd.read_csv('data/processed/clean_salary_data.csv')

FEATURES = ['Job Title', 'Years of Experience', 'Gender', 'Age']
TARGET = 'Salary'

X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore'),
     ['Job Title', 'Years of Experience', 'Gender']),
    ('num', 'passthrough', ['Age'])
])

models = {
    'GradientBoosting': GradientBoostingRegressor(n_estimators=200, random_state=42),
    'RandomForest': RandomForestRegressor(n_estimators=200, random_state=42),
    'Ridge': Ridge(alpha=1.0),
}

best_mae = float('inf')
best_model = None

for name, model in models.items():
    pipeline = Pipeline([('pre', preprocessor), ('model', model)])
    with mlflow.start_run(run_name=name):
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2  = r2_score(y_test, preds)
        mlflow.log_params({'model': name})
        mlflow.log_metrics({'mae': mae, 'r2': r2})
        mlflow.sklearn.log_model(pipeline, 'model')
        print(f'{name}: MAE=${mae:,.0f}  R2={r2:.3f}')
        if mae < best_mae:
            best_mae = mae
            best_model = pipeline

# Save best model
with open('ml/models/salary_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f'Best model saved! MAE=${best_mae:,.0f}')
