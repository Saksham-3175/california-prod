import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd

from src.config import MODEL_PATH, PIPELINE_PATH
from src.features import add_features

app = FastAPI()

model = joblib.load(MODEL_PATH)
pipeline = joblib.load(PIPELINE_PATH)   

class HouseFeatures(BaseModel):
    longitude: float
    latitude: float
    housing_median_age: float
    total_rooms: float
    total_bedrooms: float
    population: float
    households: float
    median_income: float
    ocean_proximity: str

@app.post("/predict")
def predict(data: HouseFeatures):
    try:
        df = pd.DataFrame([data.dict()])
        df = add_features(df)
        prepared = pipeline.transform(df)
        prediction = model.predict(prepared)

        return {"predicted_price": round(float(prediction[0]), 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/health")
def health():
    return {"status": "ok"}
