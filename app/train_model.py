"""
Entraînement et sérialisation du modèle de production (Jour 4, activité 4.1).

Usage (depuis le dossier app/, environnement activé) :
    python train_model.py
Produit :
    models/model.joblib   le Pipeline COMPLET (préparation + modèle) : l'API lui donne des données BRUTES
    models/model.json     la fiche du modèle (version, données, métriques de test, seuil...)
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from api.features import nettoyer

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "processed").is_dir())
DATA = ROOT / "data" / "processed"
MODELS = HERE / "models"
SEED = 42
MODEL_VERSION = "1.0.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def main() -> None:
    # TODO 4.1.a — Charger les données du projet avec un chemin relatif à DATA.
    fichier = DATA / "..."
    ...

    # TODO 4.1.b — Reproduire EXACTEMENT le découpage du J3 (développement / test).
    ...

    # TODO 4.1.c — Construire le Pipeline COMPLET avec le modèle optimisé du J3 (et choisir le seuil hors-échantillon).
    modele = Pipeline([...])

    # TODO 4.1.d — Entraîner sur le jeu de développement et évaluer UNE fois sur le test.
    metriques = {}

    # TODO 4.1.e — Sérialiser le Pipeline dans models/model.joblib et écrire la fiche models/model.json.
    fiche = {
        "model_name": "...",
        "model_version": MODEL_VERSION,
        # date, versions Python / scikit-learn, fichier de données et empreinte SHA-256,
        # variables attendues, seuil, métriques de test, limites...
    }
    MODELS.mkdir(exist_ok=True)
    print("À compléter : voir les TODO 4.1.a à 4.1.e")


if __name__ == "__main__":
    main()
