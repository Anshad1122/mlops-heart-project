from fastapi import FastAPI 
from pydantic import BaseModel 
import joblib 
import numpy as np 
 
app = FastAPI(title='Heart Disease Prediction API') 
 
model = joblib.load('models/random_forest.pkl') 
 
class PatientData(BaseModel): 
    age: float 
    sex: float 
    cp: float 
    trestbps: float 
    chol: float 
    fbs: float 
    restecg: float 
    thalach: float 
    exang: float 
    oldpeak: float 
    slope: float 
    ca: float 
    thal: float 
 
@app.get('/') 
async def root(): 
    return {'message': 'Heart Disease Prediction API'} 
 
@app.get('/health') 
async def health(): 
    return {'status': 'healthy'} 
 
@app.post('/predict') 
async def predict(patient: PatientData): 
    # Convert to array 
    features = np.array([[patient.age, patient.sex, patient.cp, patient.trestbps, 
                          patient.chol, patient.fbs, patient.restecg, patient.thalach, 
                          patient.exang, patient.oldpeak, patient.slope, patient.ca, patient.thal]]) 
 
    prediction = model.predict(features)[0] 
    probability = model.predict_proba(features)[0][1] 
 
    return { 
        'prediction': int(prediction), 
        'probability': float(probability), 
        'risk_level': 'high' if prediction == 1 else 'low', 
        'message': 'Heart disease detected' if prediction == 1 else 'No heart disease detected' 
    } 
