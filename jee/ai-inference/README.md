# ai-inference (FastAPI) — MedVision Smart

Service Python sans état qui charge U-Net, U-Net++ (et le CNN simple) exportés par le notebook (`deep-learning/resultats/export_ai_inference/`) et applique **exactement** le prétraitement d'entraînement.

## Lancer en local

```bash
pip install -r requirements.txt
uvicorn app:app --port 8000          # MODELS_DIR et API_KEY optionnels
# documentation interactive : http://localhost:8000/docs
curl -F "file=@image.png" "http://localhost:8000/predict?model=unetpp"
```

## Docker

```bash
docker build -t medvision/ai-inference .
docker run -p 8000:8000 -e API_KEY=secret \
  -v "$(pwd)/../../deep-learning/resultats/export_ai_inference:/models:ro" medvision/ai-inference
```

## Endpoints

| Méthode | Chemin | Rôle |
|---|---|---|
| GET | `/health` | `{status: UP, models_loaded}` ou 503 |
| GET | `/models` | contenu de `preprocessing.json` (taille, seuil, versions, métriques de test) |
| POST | `/predict?model=unet\|unetpp\|cnn_simple` | multipart `file` (PNG/JPEG ≤ 10 Mo), en-tête `X-API-Key` si configuré → `{model, version, threshold, mask_png_base64, mean_prob, lesion_ratio, latency_ms, input_size}` ; 401, 413, 415, 422 |

## Tests

`tests/test_api.py` contient un **test d'équivalence** : pour 8 images du jeu de test, le Dice obtenu via le service est identique (à 10⁻³ près) à celui calculé dans le notebook. Il a été exécuté avec succès sur ce poste.

```bash
python -m pytest -q tests
```

Remarque : sur le poste de développement, l'installation globale de pytest est cassée (`AttributeError: 'NodeId' object has no attribute '_str_cache'`, conflit entre deux versions installées) ; utiliser un environnement virtuel propre (`python -m venv .venv`).

Reste à faire (sprint suivant) : endpoint `/metrics` Prometheus (`prometheus-fastapi-instrumentator`), traces OpenTelemetry.
