# Image unique servant l'API et la WebApp (la commande diffère dans docker-compose.yml).
# Prérequis : python train_model.py (le modèle est copié dans l'image).
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api/ api/
COPY webapp/ webapp/
COPY models/ models/
ENV PYTHONUNBUFFERED=1
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
