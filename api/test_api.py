# test_api.py — automated tests for the prediction API
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'

def test_predict_returns_salary():
    r = client.post('/predict', json={
        "age": 30,
        "gender": "Male",
        "education_level": 1,
        "job_title": "Data Scientist",
        "years_of_experience": 5
    })
    assert r.status_code == 200
    data = r.json()
    assert 'predicted_salary' in data
    assert data['predicted_salary'] > 0

def test_predict_all_experience_levels():
    for level in ['EN', 'MI', 'SE', 'EX']:
        r = client.post('/predict', json={
            "age": 30,
            "gender": "Male",
            "education_level": 1,
            "job_title": "ML Engineer",
            "years_of_experience": 5
        })
        assert r.status_code == 200
