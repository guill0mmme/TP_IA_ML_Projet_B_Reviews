"""API de démonstration — prédiction de conversion (projet A)."""
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = next(p for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents] if (p / "data" / "processed").is_dir())
MODEL_FILE = ROOT / "models" / "conversion_model.joblib"
SEUIL = 0.655  # seuil de décision retenu au J3 (à adapter)

app = FastAPI(title="API conversion — démo", version="1.0.0")
model = joblib.load(MODEL_FILE) if MODEL_FILE.exists() else None


class Session(BaseModel):
    """Contrat d'entrée : une session de navigation (colonnes brutes du dataset)."""
    model_config = ConfigDict(extra="forbid")          # refuse les champs inconnus
    Administrative: int = Field(ge=0)
    Administrative_Duration: float = Field(ge=0)
    Informational: int = Field(ge=0)
    Informational_Duration: float = Field(ge=0)
    ProductRelated: int = Field(ge=0)
    ProductRelated_Duration: float = Field(ge=0)
    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    PageValues: float = Field(ge=0)
    SpecialDay: float = Field(ge=0, le=1)
    Month: Literal["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    OperatingSystems: int = Field(ge=1)
    Browser: int = Field(ge=1)
    Region: int = Field(ge=1)
    TrafficType: int = Field(ge=1)
    VisitorType: Literal["Returning_Visitor", "New_Visitor", "Other"]
    Weekend: bool


class Prediction(BaseModel):
    purchase_probability: float
    predicted_purchase: bool
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=Prediction)
def predict(session: Session):
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle absent : exécutez le notebook 08.")
    proba = float(model.predict_proba(pd.DataFrame([session.model_dump()]))[0, 1])
    return Prediction(purchase_probability=round(proba, 4), predicted_purchase=proba >= SEUIL, threshold=SEUIL)


@app.get("/model-info")
def model_info():
    import json
    f = MODEL_FILE.with_suffix(".json")
    if not f.exists():
        raise HTTPException(status_code=404, detail="Fiche du modèle absente")
    return json.loads(f.read_text(encoding="utf-8"))
