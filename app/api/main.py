"""
API REST de prédiction — Jour 4, activités 4.2 et 4.3.

Lancement (depuis le dossier app/, après python train_model.py) :
    uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from .schemas import PredictionInput, PredictionOutput

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "model.joblib"
META_PATH = BASE / "models" / "model.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="API — polarité d'un avis client (projet B)", version="1.0.0")

# Le modèle est chargé UNE fois au démarrage ; s'il est absent, l'API démarre quand même (/health le signale).
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {"model_version": "absent"}

SEUIL = float(meta.get("decision_threshold", 0.5))  # seuil fixé au J3 (0,67), lu dans la fiche du modèle


@app.get("/health")
def health() -> dict:
    """Fourni : état du service."""
    return {"status": "ok", "model_loaded": model is not None, "model_version": meta.get("model_version")}


# 4.3.a — Gestion des erreurs : 503 si le modèle est absent, 400 pour une règle métier,
#              gestionnaire global qui renvoie un 500 générique et journalise la trace côté serveur.

# 503 gérée par predict si le modèle est absent
# 400 pas de règle métier à gérer ici (exemple : texte trop court, probabilité ambiguë) — on renvoie quand même la prédiction avec un avertissement.

@app.exception_handler(Exception)
async def erreur_inattendue(request: Request, exc: Exception) -> JSONResponse:
    """Erreur imprévue: trace complète dans les logs côté serveur, réponse générique côté client."""
    log.exception("Erreur inattendue sur %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Erreur interne du serveur"})

@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput) -> PredictionOutput:
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé : lancez d'abord python train_model.py")
    
    # 4.2.b (1/2)— Construire l'entrée du modèle, prédire   # appliquer le seuil, renvoyer PredictionOutput.
    proba = float(model.predict_proba([payload.text])[0, 1])

    # 4.2.c — Ajouter les avertissements métier (voir le document de TP).
    warnings = []
    if len(payload.text.split()) < 4:
        warnings.append("Texte de moins de 4 mots : prédiction peu fiable.")
    if 0.4 <= proba <= 0.6:
        warnings.append("Avis ambigu (probabilité entre 0,4 et 0,6) : relecture humaine conseillée.")

    # 4.2.b (2/2)— Appliquer le seuil, renvoyer PredictionOutput.
    return PredictionOutput(
        sentiment="positive" if proba >= SEUIL else "negative",
        positive_probability=round(proba, 4),
        model_version=meta.get("model_version", "inconnue"),
        warnings=warnings,
    )


# Complémentaire C4.1 — fiche du modèle
