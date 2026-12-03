from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("iris_decision_tree.joblib")

app = FastAPI(
    title="Iris Decision Tree API",
    description="Microservicio REST con FastAPI para inferencia del dataset Iris",
    version="1.0.0",
)

artifact = None


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Longitud del sépalo (cm)")
    sepal_width: float = Field(..., gt=0, description="Ancho del sépalo (cm)")
    petal_length: float = Field(..., gt=0, description="Longitud del pétalo (cm)")
    petal_width: float = Field(..., gt=0, description="Ancho del pétalo (cm)")


@app.on_event("startup")
def load_model():
    global artifact
    if not MODEL_PATH.exists():
        raise RuntimeError(f"No se encontró '{MODEL_PATH}'. Ejecuta primero train.py.")
    artifact = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": artifact is not None}


@app.post("/predict")
def predict(features: IrisFeatures):
    if artifact is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado.")

    model = artifact["model"]
    target_names = artifact["target_names"]

    sample = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]])

    pred_idx = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0].tolist()

    return {
        "class_id": pred_idx,
        "class_name": target_names[pred_idx],
        "probabilities": {
            name: round(prob, 4) for name, prob in zip(target_names, probabilities)
        },
    }
