"""
Variables calculées — module PARTAGÉ entre l'entraînement (train_model.py) et l'API.

Fichier FOURNI complet : il reprend le code de préparation des cahiers J1 à J3.
Pourquoi un module et pas une fonction dans un notebook ? Un Pipeline sérialisé par joblib
ne contient que le NOM des fonctions qu'il utilise ; au rechargement (dans l'API), Python
doit pouvoir les importer. Une fonction définie dans un notebook est introuvable
(« AttributeError: Can't get attribute ... ») : on la place donc ici, dans un module importable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import re


def nettoyer(texte: str) -> str:
    """Même nettoyage qu'au J1 (activité 1.3.c) : minuscules, URL retirées, ponctuation retirée, négations conservées."""
    texte = str(texte).lower()
    texte = re.sub(r"https?://\S+", " ", texte)
    texte = re.sub(r"[^a-z0-9' ]+", " ", texte)
    return re.sub(r"\s+", " ", texte).strip()
