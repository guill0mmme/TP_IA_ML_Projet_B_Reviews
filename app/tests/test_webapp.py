"""
Test de l'interface Streamlit sans navigateur (streamlit.testing.v1.AppTest) — Jour 4, étape 4.5.f (bonus).

Cas testé : l'API n'est pas joignable -> l'interface affiche un message clair et ne plante pas.
"""
from __future__ import annotations

from pathlib import Path

import pytest

APP = str(Path(__file__).resolve().parents[1] / "webapp" / "app.py")


# TODO 4.5.f — (bonus) Avec AppTest, vérifier que l'interface affiche un message d'erreur quand l'API est arrêtée.
@pytest.mark.skip(reason="bonus 4.5.f à écrire")
def test_webapp_api_arretee():
    ...
