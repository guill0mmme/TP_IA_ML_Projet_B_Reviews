"""Interface de démonstration — conversion (projet A). Lancement : streamlit run demo_app/webapp.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Prédiction de conversion", page_icon="🛒")
st.title("🛒 Probabilité d'achat d'une session")

with st.form("session"):
    col1, col2 = st.columns(2)
    with col1:
        product = st.number_input("Pages produits vues", min_value=0, value=25)
        product_d = st.number_input("Durée sur les pages produits (s)", min_value=0.0, value=900.0)
        page_values = st.number_input("PageValues", min_value=0.0, value=12.5)
        exit_r = st.slider("ExitRates", 0.0, 0.2, 0.03)
    with col2:
        month = st.selectbox("Mois", ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], index=8)
        visitor = st.selectbox("Type de visiteur", ["Returning_Visitor", "New_Visitor", "Other"])
        weekend = st.checkbox("Week-end")
    envoye = st.form_submit_button("Prédire")

if envoye:
    payload = {"Administrative": 2, "Administrative_Duration": 45.0, "Informational": 0, "Informational_Duration": 0.0,
               "ProductRelated": product, "ProductRelated_Duration": product_d, "BounceRates": 0.01, "ExitRates": exit_r,
               "PageValues": page_values, "SpecialDay": 0.0, "Month": month, "OperatingSystems": 2, "Browser": 2,
               "Region": 1, "TrafficType": 2, "VisitorType": visitor, "Weekend": weekend}
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    except requests.exceptions.RequestException:
        st.error(f"API injoignable ({API_URL}). Démarrez-la : uvicorn api:app --app-dir demo_app")
    else:
        if r.ok:
            res = r.json()
            st.metric("Probabilité d'achat", f"{res['purchase_probability']:.1%}")
            if res["predicted_purchase"]:
                st.success("Session à fort potentiel : action commerciale recommandée.")
            else:
                st.info("Potentiel d'achat faible.")
        else:
            st.error(f"Erreur {r.status_code} : {r.json().get('detail')}")

st.divider()
st.subheader("Scorer un fichier de sessions")
fichier = st.file_uploader("CSV au format du dataset (sans la colonne Revenue)", type="csv")
if fichier is not None:
    import pandas as pd
    df = pd.read_csv(fichier).drop(columns=["Revenue"], errors="ignore")
    probas = []
    for rec in df.to_dict(orient="records"):
        r = requests.post(f"{API_URL}/predict", json=rec, timeout=10)
        probas.append(r.json()["purchase_probability"] if r.ok else None)
    df["purchase_probability"] = probas
    df = df.sort_values("purchase_probability", ascending=False)
    st.dataframe(df.head(50))
    st.download_button("Télécharger les scores", df.to_csv(index=False), "scores.csv", "text/csv")
