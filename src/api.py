from fastapi import FastAPI
import pandas as pd
import joblib
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Heart Disease Prediction API")
app.mount("/static", StaticFiles(directory="heart-ui"), name="static")

# Charger le modèle
model = joblib.load("models/heart_model.pkl")

class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

# Ouvre ton interface HTML
@app.get("/")
def home():
    return FileResponse("heart-ui/index.html")

# Endpoint de prédiction
@app.post("/predict")
def predict(patient: PatientData):

    df = pd.DataFrame([patient.dict()])

    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return {
        "prediction": int(pred),
        "probability": float(prob)
    }