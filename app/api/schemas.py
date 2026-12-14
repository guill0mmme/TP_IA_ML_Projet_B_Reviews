"""
Contrat d'entrée / sortie de l'API (Pydantic) — Jour 4, activité 4.2.

La validation est faite ICI, avant toute prédiction : types, bornes, valeurs autorisées.
Une requête invalide reçoit une réponse 422 détaillée au lieu d'une prédiction absurde.
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# TODO 4.2.a — Déclarer le contrat d'entrée : types, bornes (Field(ge=..., le=...)), valeurs autorisées (Literal),
#              extra="forbid" (champ inconnu refusé) et un exemple (json_schema_extra).


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str  # ... compléter : longueur minimale et maximale, refus d'un texte vide


class PredictionOutput(BaseModel):
    """Réponse de POST /predict (fournie)."""
    sentiment: Literal["positive", "negative"]
    positive_probability: float
    model_version: str
    warnings: list[str] = []
