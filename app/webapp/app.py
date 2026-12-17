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
    try:
        r = requests.request(methode, f"{API_URL}{chemin}", json=donnees, timeout=TIMEOUT)
    except requests.exceptions.RequestException:
        st.error(f"API injoignable à l'adresse : {API_URL} "
                "(vérifier que l'API est bien démarrée dans un autre terminal)")
        return None

    if r.status_code == 422:
        st.error("Données refusées par l'API :")
        for erreur in r.json()["detail"]:
            champ = " > ".join(str(x) for x in erreur["loc"][1:]) or "corps de la requête"
            st.write(f"- {champ} : {erreur['msg']}")
        return None

    if r.status_code >= 400:
        try:
            detail =  r.json().get("detail")
        except ValueError:
            detail = r.text
        st.error(f"Erreur {r.status_code} : {detail}")
        return None

    return r.json()


with st.sidebar:
    etat = appeler_api("GET", "/health")
    if etat:
        st.success(f"API joignable — modèle chargé : {etat['model_loaded']} (version {etat['model_version']})")

# TODO 4.4.d — Afficher en permanence les limites du modèle.
st.info("Ce modèle classe la polarité d'un avis client (positif ou négatif) ; "
        "il ne détecte pas les faux avis. Les avis sont en anglais uniquement.")

# TODO 4.4.a — Créer les widgets de saisie adaptés aux variables attendues par l'API.
texte = st.text_area("Avis client (en anglais)",
                    value="Great product, works exactly as described. Fast delivery.",
                    height=150, max_chars=5000)
donnees = {"text": texte}

# TODO 4.4.b — Au clic, envoyer la requête à POST /predict et afficher le résultat de façon compréhensible (st.metric).
if st.button("Prédire", type="primary"):
    resultat = appeler_api("POST", "/predict", donnees)
    if resultat:
        col1, col2 = st.columns(2)
        col1.metric("Sentiment prédit", "Positif" if resultat["sentiment"] == "positive" else "Négatif")
        col2.metric("Probabilité que l'avis soit positif", f"{resultat['positive_probability']:.1%}")

        if resultat["sentiment"] == "negative":
            st.error("Avis négatif : à transmettre en priorité au service client.")
        else:
            st.success("Avis positif : pas de traitement prioritaire.")

        for avertissement in resultat["warnings"]:
            st.warning(avertissement)

        st.caption(f"Version du modèle : {resultat['model_version']}")
