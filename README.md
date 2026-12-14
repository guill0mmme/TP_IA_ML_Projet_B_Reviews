# Kit projet B — AI-Powered Review & Customer Experience Platform

Module **Intelligence Artificielle — Machine Learning** (4 jours).

**Toutes les consignes, dans l'ordre, sont dans `TP_PROJET_B_MACHINE_LEARNING.pdf`** (installation, données,
Jour 1 à Jour 4, étapes détaillées, résultats attendus, livrables, tests, évaluation).
Le code s'écrit dans les **cahiers de TP** (`notebooks/tp/`) puis dans `app/` : chaque cellule ou `TODO`
porte le même numéro d'étape que le document de TP. Le support de cours (slides) est dans `1_COURS_SLIDES/`.

```text
3_PROJET_B_REVIEWS/
├── TP_PROJET_B_MACHINE_LEARNING.pdf   ← document unique de TP (à suivre dans l'ordre)
├── requirements.txt                    ← dépendances (Python 3.11)
├── data/processed/                     ← données prêtes à l'emploi
├── data/samples/                       ← petits extraits pour tester
├── data/dictionnaires/                 ← dictionnaires de données
├── notebooks/tp/                       ← VOS CAHIERS : TP_J1_B, TP_J2_B, TP_J3_B (étapes numérotées, à rendre)
├── notebooks/cours/                    ← 01 à 10 : démonstrations du cours (à lire et exécuter, rien à rendre)
├── app/                                ← Jour 4 : squelette API FastAPI + WebApp Streamlit + tests (TODO 4.x.y)
├── models/  outputs/                   ← dossiers de travail (remplis par vos notebooks)
```

Démarrage :
```bash
python3.11 -m venv .venv && source .venv/bin/activate     # Windows : py -3.11 -m venv .venv ; .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab                                               # lancer depuis CE dossier
```
