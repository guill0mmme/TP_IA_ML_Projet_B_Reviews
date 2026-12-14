# Application du projet — Jour 4

Squelette à compléter. **Chaque `TODO 4.x.y` correspond à l'étape 4.x.y du document de TP**, qui donne la consigne détaillée, l'aide et le résultat attendu. Travaillez dans l'ordre 4.1 → 4.6.

```text
app/
├── train_model.py       4.1   entraîner et sérialiser le Pipeline complet -> models/model.joblib + model.json
├── api/
│   ├── features.py            fourni : variables calculées, partagées par l'entraînement et l'API
│   ├── schemas.py       4.2.a contrat d'entrée Pydantic
│   └── main.py          4.2.b-c, 4.3.a  /health (fourni), POST /predict, gestion des erreurs
├── webapp/app.py        4.4   interface Streamlit qui APPELLE l'API
├── tests/               4.5   tests pytest (test_api.py) et test de l'interface (test_webapp.py, bonus)
├── models/                    artefacts produits par train_model.py
└── Dockerfile, docker-compose.yml   déploiement (bonus)
```

## Commandes (depuis ce dossier `app/`, environnement Python activé)

```bash
python train_model.py                                    # 1. entraîner -> models/
python -c "import joblib; print(type(joblib.load('models/model.joblib')))"   # 2. rechargement dans un autre processus
uvicorn api.main:app --reload                            # 3. API : http://127.0.0.1:8000/docs
streamlit run webapp/app.py                              # 4. WebApp (2e terminal) : http://localhost:8501
pytest -q                                                # 5. tests
```
