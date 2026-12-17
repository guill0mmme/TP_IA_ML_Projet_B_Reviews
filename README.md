# Kit projet B — AI-Powered Review & Customer Experience Platform

Module **Intelligence Artificielle — Machine Learning** (4 jours).

**Toutes les consignes, dans l'ordre, sont dans `TP_PROJET_B_MACHINE_LEARNING.pdf`** (installation, données,
Jour 1 à Jour 4, étapes détaillées, résultats attendus, livrables, tests, évaluation).
Le code s'écrit dans les **cahiers de TP** (`notebooks/tp/`) puis dans `app/` : chaque cellule ou `TODO`
porte le même numéro d'étape que le document de TP. Le support de cours (slides) est dans `1_COURS_SLIDES/`.

## 1. Objectif

Ce projet classe automatiquement un avis client rédigé en anglais comme **positif** ou **négatif**.
Il aide la direction de l'expérience client à **repérer et traiter en priorité les avis négatifs**.

Le modèle est un pipeline scikit-learn (nettoyage du texte, TF-IDF sur les mots et paires de mots,
régression logistique). Il est servi par une **API FastAPI** et utilisable depuis une **interface Streamlit**.

### Limites (à lire avant toute utilisation)

- Le modèle prédit la **polarité** d'un avis. Il **ne détecte pas les faux avis** : un avis positif
  inventé sera classé « positif ».
- Il a été entraîné sur des **avis Amazon en anglais** : il n'est pas fiable sur d'autres langues
  ni sur des textes très différents (tweets, messages courts, jargon métier).
- Il n'a **pas de classe neutre** : les avis 3 étoiles ont été exclus de l'entraînement. Un avis
  mitigé sera forcé vers « positif » ou « négatif ». L'API signale ces cas par un avertissement
  (probabilité entre 0,4 et 0,6).
- Sur un texte de moins de 4 mots, la prédiction est peu fiable (avertissement renvoyé par l'API).
- Environ **1 avis sur 10 est mal classé** (voir la section Performances).

## 2. Structure du dépôt

```text
.
├── README.md                     ce fichier
├── requirements.txt              dépendances du module (Python 3.11)
├── data/
│   ├── processed/projet_B/       amazon_reviews_30k.csv (données d'entraînement, non versionnées)
│   └── dictionnaires/            description des colonnes
├── notebooks/
│   ├── tp/                       cahiers TP_J1_B, TP_J2_B, TP_J3_B (exploration, comparaison, optimisation)
│   └── cours/                    notebooks de démonstration du cours
├── outputs/                      tableaux produits par les cahiers (J2, J3)
├── preuves_J4/                   captures de la recette manuelle de l'API (4.3.b)
└── app/
    ├── train_model.py            entraîne et sérialise le pipeline -> models/
    ├── api/
    │   ├── features.py           fonction nettoyer(), partagée par l'entraînement et l'API
    │   ├── schemas.py            contrat d'entrée / sortie (Pydantic)
    │   └── main.py               API FastAPI : GET /health, POST /predict, gestion des erreurs
    ├── webapp/app.py             interface Streamlit (appelle l'API)
    ├── tests/                    tests automatisés (pytest)
    ├── models/                   model.joblib (pipeline) + model.json (fiche du modèle)
    └── Dockerfile, docker-compose.yml   déploiement en conteneurs (bonus)
```

## 3. Installation

Prérequis : **Python 3.11** et le fichier de données `data/processed/projet_B/amazon_reviews_30k.csv`.

Depuis la racine du dépôt :

```bash
python3.11 -m venv .venv
source .venv/bin/activate              # Windows (PowerShell) : .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cd app
```

Sous Windows, si l'activation est refusée : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Toutes les commandes suivantes se lancent **depuis le dossier `app/`**, environnement activé.

## 4. Commandes, dans l'ordre

```bash
# 1. Entraîner le modèle et le sauvegarder dans models/ (environ 1 minute)
python train_model.py

# 2. Vérifier que le modèle se recharge dans un autre processus
python -c "import joblib; print(type(joblib.load('models/model.joblib')))"
#    -> <class 'sklearn.pipeline.Pipeline'>

# 3. Lancer l'API (terminal 1)
uvicorn api.main:app --reload
#    -> documentation interactive : http://127.0.0.1:8000/docs

# 4. Lancer l'interface (terminal 2, environnement activé)
streamlit run webapp/app.py
#    -> http://localhost:8501

# 5. Lancer les tests automatisés
pytest -q
```

L'interface Streamlit ne charge jamais le modèle : elle appelle l'API, qui doit donc être lancée avant.

## 5. Exemple de requête

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Great product, works perfectly and arrived on time."}'
```

Réponse obtenue (code 200) :

```json
{"sentiment":"positive","positive_probability":1.0,"model_version":"1.0.0","warnings":["Texte de moins de 4 mots : prédiction peu fiable."]}
```

Codes de réponse de l'API :

| Code | Signification | Exemple |
|---|---|---|
| 200 | prédiction renvoyée | texte valide |
| 422 | requête hors contrat | texte de moins de 3 caractères, champ `text` absent, champ en trop (`label`) |
| 503 | modèle indisponible | `models/model.joblib` absent : lancer `python train_model.py` |
| 500 | erreur interne | message générique ; le détail est dans les journaux du serveur |

## 6. Performances

Modèle mis en service (version **1.0.0**) : TF-IDF (mots et paires de mots, `min_df=3`, `sublinear_tf`)
et régression logistique (`C=8`), seuil de décision **0,5**.
Hyperparamètres choisis par validation croisée sur le jeu de développement (24 000 avis).

Évaluation **unique** sur le jeu de test (6 000 avis jamais utilisés pour l'entraînement ni pour les réglages) :

| Métrique | Valeur |
|---|---|
| Accuracy | 0,9028 |
| Precision | 0,9073 |
| Recall | 0,8973 |
| F1 | 0,9023 |
| ROC AUC | 0,9653 |

En pratique : sur 100 avis, environ 90 sont bien classés. La référence naïve (toujours prédire la
même classe) obtient 0,50. Le détail des métriques, la date d'entraînement, les versions des
bibliothèques et l'empreinte SHA-256 des données sont dans `app/models/model.json`.

## 7. Auteurs

- ANTOGNELLI Pauline
- MOZIAN Guillaume
