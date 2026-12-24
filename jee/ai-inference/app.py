"""ai-inference — service FastAPI de MedVision Smart (SAI-3).

Charge les modèles TorchScript et le manifeste `preprocessing.json` exportés par l'entraînement et applique
EXACTEMENT le même prétraitement :
- format « letterbox » (paquet medvision_research) : niveaux de gris répliqués sur 3 canaux, côté le plus long
  ramené à SIZE (bilinéaire), padding centré, /255 ; la probabilité est ramenée aux dimensions d'origine
  (retrait du padding, bilinéaire), puis seuil et surface minimale CALIBRÉS SUR LA VALIDATION ;
- format « resize » (notebook de l'étape 1) : RGB redimensionné à SIZE x SIZE, /255, seuil 0,5.

Variables : MODELS_DIR (dossier du manifeste), API_KEY (en-tête X-API-Key, désactivé si vide), TORCH_THREADS.
Lancement : uvicorn app:app --host 0.0.0.0 --port 8000
"""
import base64
import io
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from prometheus_client import Counter, Histogram, make_asgi_app

MODELS_DIR = (Path(os.environ['MODELS_DIR']) if os.environ.get('MODELS_DIR')
              else Path(__file__).resolve().parents[2] / 'deep-learning' / 'resultats' / 'export_ai_inference')
API_KEY = os.environ.get('API_KEY', '')
MAX_BYTES = 10 * 1024 * 1024
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '2')))

app = FastAPI(title='MedVision ai-inference', version='2.0.0',
              description='Segmentation U-Net / U-Net++ des lésions sur échographie (BUSI). Usage pédagogique, aucun diagnostic.')
app.mount('/metrics', make_asgi_app())
PREDICTIONS = Counter('medvision_ai_predictions_total', 'Prédictions servies', ['model'])
LATENCY = Histogram('medvision_ai_latency_seconds', 'Latence de /predict (prétraitement + réseau + post-traitement)', ['model'],
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))

MANIFEST: dict = {}
MODELS: dict = {}


def load_models(directory: Path = MODELS_DIR) -> None:
    MANIFEST.clear()
    MODELS.clear()
    MANIFEST.update(json.loads((directory / 'preprocessing.json').read_text(encoding='utf-8')))
    for slug, info in MANIFEST['modeles'].items():
        model = torch.jit.load(str(directory / info['fichier']), map_location='cpu')
        model.eval()
        MODELS[slug] = model


@app.on_event('startup')
def _startup() -> None:
    load_models()


def check_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail='Clé X-API-Key invalide')


# ------------------------------------------------------------------ prétraitements
def letterbox(gray: np.ndarray, size: int):
    h, w = gray.shape
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.zeros((size, size), np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, (h, w, nh, nw, top, left)


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0 or not mask.any():
        return mask
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def probability(slug: str, image: Image.Image) -> np.ndarray:
    """Carte de probabilité aux dimensions d'origine (H, W)."""
    size = int(MANIFEST['size'])
    model = MODELS[slug]
    if MANIFEST.get('preprocess') == 'letterbox':
        gray = np.asarray(image.convert('L'))
        small, (h, w, nh, nw, top, left) = letterbox(gray, size)
        x = torch.from_numpy(small).float().div(255)[None, None].expand(1, 3, size, size).contiguous()
        with torch.no_grad():
            prob = torch.sigmoid(model(x))[0, 0].numpy()
        crop = prob[top:top + nh, left:left + nw]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = image.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].contiguous()
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0].numpy()
    return cv2.resize(prob, image.size, interpolation=cv2.INTER_LINEAR)


def predict_array(slug: str, image: Image.Image) -> dict:
    info = MANIFEST['modeles'][slug]
    threshold = float(info.get('threshold', MANIFEST.get('seuil', 0.5)))
    min_frac = float(info.get('min_area_frac', 0.0))
    start = time.perf_counter()
    prob = probability(slug, image)
    mask = remove_small(prob >= threshold, int(min_frac * prob.size))
    latency = 1000 * (time.perf_counter() - start)
    mean_prob = float(prob[mask].mean()) if mask.any() else float(1 - prob.mean())
    buffer = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8)).save(buffer, format='PNG')
    return {'model': slug, 'version': info['version'], 'threshold': threshold, 'min_area_px': int(min_frac * prob.size),
            'preprocess': MANIFEST.get('preprocess', 'resize'), 'input_size': int(MANIFEST['size']),
            'mask_png_base64': base64.b64encode(buffer.getvalue()).decode('ascii'),
            'mean_prob': round(mean_prob, 5), 'lesion_ratio': round(float(mask.mean()), 6),
            'latency_ms': round(latency, 3), 'mask': mask}


@app.get('/health')
def health():
    if not MODELS:
        raise HTTPException(status_code=503, detail='Modèles non chargés')
    return {'status': 'UP', 'models_loaded': sorted(MODELS), 'preprocess': MANIFEST.get('preprocess', 'resize')}


@app.get('/models')
def models():
    return MANIFEST


@app.post('/predict', dependencies=[Depends(check_key)])
async def predict(file: UploadFile = File(...), model: str = Query('unetpp', pattern='^[a-z0-9_]+$')):
    if model not in MODELS:
        raise HTTPException(status_code=422, detail=f'Modèle inconnu : {model} (disponibles : {sorted(MODELS)})')
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail='Image trop volumineuse (> 10 Mo)')
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=415, detail='Format non supporté (PNG ou JPEG attendu)')
    if image.format not in {'PNG', 'JPEG'}:
        raise HTTPException(status_code=415, detail='Format non supporté (PNG ou JPEG attendu)')
    # Calcul bloquant (PyTorch, OpenCV) hors de la boucle d'événements : sinon les requêtes simultanées sont
    # traitées une par une et /health ne répond plus pendant les inférences. PyTorch libère le GIL pendant le calcul.
    with LATENCY.labels(model).time():
        result = await run_in_threadpool(predict_array, model, image)
    PREDICTIONS.labels(model).inc()
    result.pop('mask')
    return result
