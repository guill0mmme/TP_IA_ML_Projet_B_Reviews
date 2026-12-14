"""
Interface Streamlit — Jour 4, activité 4.4.

L'interface NE charge PAS le modèle : elle APPELLE l'API (séparation front / back).
Lancement (depuis app/, l'API étant démarrée dans un autre terminal) :
    streamlit run webapp/app.py
Variable d'environnement : API_URL (défaut http://127.0.0.1:8000)
"""
from __future__ import annotations

import os
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 10

st.set_page_config(page_title="Sentiment des avis", page_icon="💬")
st.title("Polarité d'un avis client")


def appeler_api(methode: str, chemin: str, donnees: dict | None = None):
    """Appel HTTP avec messages d'erreur compréhensibles."""
    # TODO 4.4.c — Gérer : API injoignable (message clair, pas de plantage), 422 (champs refusés), autres codes >= 400.
    r = requests.request(methode, f"{API_URL}{chemin}", json=donnees, timeout=TIMEOUT)
    return r.json()


with st.sidebar:
    etat = appeler_api("GET", "/health")
    if etat:
        st.success(f"API joignable — modèle chargé : {etat['model_loaded']} (version {etat['model_version']})")

# TODO 4.4.d — Afficher en permanence les limites du modèle.

# TODO 4.4.a — Créer les widgets de saisie adaptés aux variables attendues par l'API.
donnees = {}

# TODO 4.4.b — Au clic, envoyer la requête à POST /predict et afficher le résultat de façon compréhensible (st.metric).
if st.button("Prédire", type="primary"):
    resultat = appeler_api("POST", "/predict", donnees)
    st.json(resultat)
