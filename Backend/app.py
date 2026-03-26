from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Load Models
# -----------------------------

medicine_model = joblib.load("../model/medicine_model.pkl")
dosage_model = joblib.load("../model/medicine_dosage_model.pkl")
frequency_model = joblib.load("../model/frequency_model.pkl")
recovery_model = joblib.load("../model/recovery_model.pkl")
duration_model = joblib.load("../model/duration_model.pkl")

# Load encoders
encoders = joblib.load("../model/encoders.pkl")

# -----------------------------
# Input Schema
# -----------------------------

class PatientData(BaseModel):
    name: str
    age: int
    gender: str
    height: float
    weight: float
    bmi: float
    chronicConditions: list
    drugAllergies: list
    geneticDisorders: list
    symptoms: list
    diagnosis: str


@app.get("/")
def home():
    return {"message": "Medicine Dosage Predictor API Running"}


# -----------------------------
# Helper Encoder Function
# -----------------------------

def safe_transform(encoder, value):
    try:
        return encoder.transform([value])[0]
    except ValueError:
        # If value not found, use the first class as default
        return 0


# -----------------------------
# Prediction API
# -----------------------------

@app.post("/predict")
def predict(data: PatientData):
    try:
        # Encode gender
        gender_map = {"Male": 1, "Female": 0}
        gender = gender_map.get(data.gender, 0)

        # Encode categorical inputs
        chronic_value = data.chronicConditions[0] if data.chronicConditions else "None"
        chronic = safe_transform(encoders["Chronic_Conditions"], chronic_value)

        allergy_value = data.drugAllergies[0] if data.drugAllergies else "None"
        allergy = safe_transform(encoders["Drug_Allergies"], allergy_value)

        genetic_value = data.geneticDisorders[0] if data.geneticDisorders else "None"
        genetic = safe_transform(encoders["Genetic_Disorders"], genetic_value)

        #symptom_value = data.symptoms[0] if data.symptoms else "None"
        symptom_value = "; ".join(data.symptoms) if data.symptoms else "None"
        symptom = safe_transform(encoders["Symptoms"], symptom_value)

        diagnosis = safe_transform(encoders["Diagnosis"], data.diagnosis)

        # -----------------------------
        # Create Feature Array
        # -----------------------------

        features = np.array([[
            data.age,
            gender,
            data.height,
            data.weight,
            data.bmi,
            chronic,
            allergy,
            genetic,
            symptom,
            diagnosis
        ]])

        # -----------------------------
        # Model Predictions
        # -----------------------------

        medicine_pred = medicine_model.predict(features)[0]
        medicine_proba = medicine_model.predict_proba(features)
        confidence = round(np.max(medicine_proba) * 100, 2)
        dosage_pred = dosage_model.predict(features)[0]
        frequency_pred = frequency_model.predict(features)[0]
        duration_pred = duration_model.predict(features)[0]
        recovery_pred = recovery_model.predict(features)[0]

        # -----------------------------
        # Decode Predictions
        # -----------------------------

        medicine = encoders["Medication"].inverse_transform([int(medicine_pred)])[0]
        frequency = encoders["Frequency"].inverse_transform([int(frequency_pred)])[0]

        # Duration and recovery are numeric predictions
        duration = int(duration_pred)
        recovery = int(recovery_pred)

        #dosage_value = float(dosage_pred)        
        dosage_value = round(dosage_pred / 50) * 50

        # -----------------------------
        # Response
        # -----------------------------

        return {
            "recommended_medicine": medicine,
            "dosage_value": dosage_value,
            "dosage_unit": "mg",
            "dosage_display": f"{round(dosage_value,2)} mg",
            "frequency": frequency,
            "duration": f"{duration} days",
            "estimated_recovery_days": recovery,
            "confidence": f"{confidence}%",
            "patient_name": data.name,
            "success": True
        }
    except Exception as e:
        print(f"Error in prediction: {e}")
        return {"error": str(e), "success": False}