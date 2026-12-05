
from pathlib import Path
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent

model = joblib.load(ROOT / "models" / "water_quality_model.joblib")
encoder = joblib.load(ROOT / "models" / "label_encoder.joblib")

app = FastAPI(
    title="Water Quality Classification API",
    description="Predict whether water is potable or non-potable.",
    version="1.0"
)


class WaterQualityInput(BaseModel):
    ph: float
    hardness: float
    solids: float
    chloramines: float
    sulfate: float
    conductivity: float
    organic_carbon: float
    trihalomethanes: float
    turbidity: float


@app.get("/")
def home():
    return {"message": "Water Quality Classification API is running"}


@app.post("/predict")
def predict_water_quality(data: WaterQualityInput):
    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)
    result = encoder.inverse_transform(prediction)[0]

    return {
        "prediction": result,
        "status": "success"
    }
