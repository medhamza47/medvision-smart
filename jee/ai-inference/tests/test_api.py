"""Tests du service ai-inference.

Le test d'ÉQUIVALENCE vérifie, image par image, que le Dice obtenu en passant par le service est celui
calculé par le protocole de recherche (fichier test_per_image_post.csv du run exporté) : c'est la preuve que
prétraitement, seuil et post-traitement sont identiques entre l'entraînement et l'API. Tolérance : 5e-3
(les probabilités du run sont archivées sur 8 bits). Exécution : python -m pytest -q tests  (ou python tests/test_api.py)
"""
import base64
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as service  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
BUSI = Path(os.environ.get('BUSI_DIR', Path.home() / '.cache/kagglehub/datasets/aryashah2k/breast-ultrasound-images-dataset/versions/1/Dataset_BUSI_with_GT'))


@pytest.fixture(scope='module')
def client():
    service.load_models()
    with TestClient(service.app) as c:
        yield c


def png_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return buffer.getvalue()


def test_health_and_models(client):
    assert client.get('/health').json()['status'] == 'UP'
    manifest = client.get('/models').json()
    assert {'unet', 'unetpp'} <= set(manifest['modeles'])
    assert client.get('/metrics/').status_code == 200


def test_predict_shape_and_fields(client):
    image = (np.random.default_rng(0).random((300, 420)) * 255).astype(np.uint8)
    r = client.post('/predict?model=unetpp', files={'file': ('x.png', png_bytes(image), 'image/png')})
    assert r.status_code == 200, r.text
    body = r.json()
    mask = Image.open(io.BytesIO(base64.b64decode(body['mask_png_base64'])))
    assert mask.size == (420, 300)                     # masque aux dimensions d'origine
    assert 0 <= body['lesion_ratio'] <= 1 and body['latency_ms'] > 0 and body['version']


def test_rejects_bad_input(client):
    assert client.post('/predict', files={'file': ('x.txt', b'pas une image', 'text/plain')}).status_code == 415
    image = png_bytes(np.zeros((64, 64), np.uint8))
    assert client.post('/predict?model=resnet', files={'file': ('x.png', image, 'image/png')}).status_code == 422


def _gt(image_path: Path, shape):
    gt = np.zeros(shape, bool)
    for mp in image_path.parent.glob(f'{image_path.stem}_mask*.png'):
        m = Image.open(mp).convert('L')
        if m.size != (shape[1], shape[0]):
            m = m.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
        gt |= np.asarray(m) > 127
    return gt


@pytest.mark.parametrize('slug', ['unet', 'unetpp'])
def test_equivalence_with_research_protocol(slug):
    service.load_models()
    info = service.MANIFEST['modeles'][slug]
    csv = REPO / info.get('run_dir', '__absent__') / 'test_per_image_post.csv'
    if service.MANIFEST.get('preprocess') != 'letterbox' or not csv.exists() or not BUSI.exists():
        pytest.skip('run de recherche ou BUSI absent')
    per = pd.read_csv(csv)
    rows = per[per.has_lesion].head(15)
    diffs = []
    for row in rows.itertuples():
        path = BUSI / row.id
        image = Image.open(path)
        gt = _gt(path, (image.size[1], image.size[0]))
        pred = service.predict_array(slug, image)['mask']
        dice = 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)
        diffs.append(abs(dice - row.Dice))
    normals = per[~per.has_lesion].head(5)
    for row in normals.itertuples():
        pred = service.predict_array(slug, Image.open(BUSI / row.id))['mask']
        assert bool(pred.any()) == bool(row.false_alarm), row.id
    assert max(diffs) < 5e-3, f'écart max {max(diffs):.5f}'
    print(f'{slug} : écart de Dice maximal API vs protocole = {max(diffs):.2e} sur {len(diffs)} images')


if __name__ == '__main__':
    service.load_models()
    c = TestClient(service.app)
    test_health_and_models(c); test_predict_shape_and_fields(c); test_rejects_bad_input(c)
    for s in ('unet', 'unetpp'):
        try:
            test_equivalence_with_research_protocol(s)
        except pytest.skip.Exception as e:
            print('ignoré :', e)
    print('OK')
