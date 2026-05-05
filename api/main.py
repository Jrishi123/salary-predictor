# main.py — FastAPI salary prediction service

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator
import pickle
import os
import pandas as pd

app = FastAPI(title='Salary Predictor API', version='1.0')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*']
)

Instrumentator().instrument(app).expose(app)

MODEL_PATH = os.getenv('MODEL_PATH', '../ml/models/salary_model.pkl')

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

# Request schema
class PredictRequest(BaseModel):
    age: int
    gender: str
    education_level: int
    job_title: str
    years_of_experience: int

# Response schema
class PredictResponse(BaseModel):
    predicted_salary: float

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.post('/predict', response_model=PredictResponse)
def predict(req: PredictRequest):

    df = pd.DataFrame([{
        "Age": req.age,
        "Gender": req.gender,
        "Education Level": req.education_level,
        "Job Title": req.job_title,
        "Years of Experience": req.years_of_experience
    }])

    salary = float(model.predict(df)[0])

    return PredictResponse(
        predicted_salary=round(salary, 2)
    )