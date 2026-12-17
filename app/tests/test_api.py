"""
Tests automatisés de l'API — Jour 4, activité 4.5.

Lancement (depuis app/, après python train_model.py) :
    pytest -q
TestClient appelle l'API sans lancer de serveur.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app, model

client = TestClient(app)
avec_modele = pytest.mark.skipif(model is None, reason="modèle absent : lancez python train_model.py")

EXEMPLE = {"text": "Great product, works exactly as described. Fast delivery."}


def test_health():
    """Fourni."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# 4.5.a — Test d'une prédiction valide : statut 200, format de la réponse, bornes de la valeur prédite.
@avec_modele
def test_prediction_valide():
    r = client.post("/predict", json=EXEMPLE)
    assert r.status_code == 200
    rep = r.json()
    for champ in ["sentiment", "positive_probability", "model_version", "warnings"]:
        assert champ in rep
    assert rep["sentiment"] in {"positive", "negative"}
    assert 0 <= rep["positive_probability"] <= 1

# 4.5.b — Test d'une valeur hors bornes -> 422.
@pytest.mark.parametrize("texte", ["ok", "a" * 5001, "     "])
def test_texte_hors_bornes(texte):
    r = client.post("/predict", json={"text": texte})
    assert r.status_code == 422

# 4.5.c — Test d'un champ manquant -> 422.
def test_champ_manquant():
    r = client.post("/predict", json={})
    assert r.status_code == 422


# 4.5.d — Champ en trop (la cible !)
def test_champ_en_trop():
    r = client.post("/predict", json={**EXEMPLE, "label": 1})
    assert r.status_code == 422

# 4.5.e — Test de cohérence métier (voir le document de TP).
@avec_modele
def test_avis_positif():
    texte = "Absolutely love it! Best purchase I have made this year, I highly recommend it."
    assert client.post("/predict", json={"text": texte}).json()["sentiment"] == "positive"


@avec_modele
def test_avis_negatif():
    texte = "Terrible quality, it broke after two days. Complete waste of money, do not buy."
    assert client.post("/predict", json={"text": texte}).json()["sentiment"] == "negative"


@avec_modele
def test_avertissement_texte_court():
    rep = client.post("/predict", json={"text": "Great"}).json()
    assert any("peu fiable" in w for w in rep["warnings"])
