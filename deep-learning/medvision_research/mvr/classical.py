"""Références conservées (fiche §1.2) : Otsu, Random Forest et YOLO11n-seg pré-entraîné COCO.
Elles produisent le même format que les réseaux (predictions.npz + meta.json) puis passent par
`evaluate_run` : calibration sur validation et métriques dans les dimensions d'origine.
Pour YOLO, la « probabilité » d'un pixel est la confiance maximale des instances qui le couvrent.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from . import data as D
from .train import evaluate_run, set_seed


def _save(out_dir, S, probs, meta, busi, lbs):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / 'predictions.npz',
                        **{f'{p}_prob': (np.clip(probs[p], 0, 1) * 255).round().astype(np.uint8) for p in ('val', 'test')},
                        **{f'{p}_idx': S[p] for p in S})
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, default=float), encoding='utf-8')
    return evaluate_run(out_dir, busi=busi, lbs=lbs)


def _dice_les(P, Y):
    d = [2 * (p & y).sum() / (p.sum() + y.sum()) for p, y in zip(P, Y) if y.any()]
    return float(np.mean(d))


def run_otsu(cfg, seed, out_dir: Path):
    busi = D.load_busi(); X, Y, V, lbs = D.prepare(busi, cfg['size'])
    S = {k: busi.idx(k) for k in ('train', 'val', 'test')}

    def otsu(x, v, blur, invert, open_k):
        g = cv2.GaussianBlur(x, (blur, blur), 0) if blur else x
        t, _ = cv2.threshold(g[v][:, None], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        m = (g < t) if invert else (g > t)
        m &= v
        if open_k:
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8)).astype(bool)
        return m.astype(np.float32)
    grid = [dict(blur=b, invert=i, open_k=o) for b in (0, 5, 9) for i in (False, True) for o in (0, 5)]
    t0 = time.perf_counter()
    best = max(grid, key=lambda hp: _dice_les([otsu(X[i], V[i], **hp) > 0 for i in S['val']], Y[S['val']]))
    probs = {p: np.stack([otsu(X[i], V[i], **best) for i in S[p]]) for p in ('val', 'test')}
    meta = {'config': dict(cfg, **best), 'seed': seed, 'params': 0, 'train_time_s': time.perf_counter() - t0,
            'latency': None, 'epochs_run': 0}
    return _save(out_dir, S, probs, meta, busi, lbs)


def _rf_features(x, size):
    g = x.astype(np.float32); f = [g]
    for s in (2, 4, 8):
        b = cv2.GaussianBlur(g, (0, 0), s); f.append(b)
        f.append(np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), s) - b * b, 0)))
    b2 = cv2.GaussianBlur(g, (0, 0), 2)
    f.append(np.hypot(cv2.Sobel(b2, cv2.CV_32F, 1, 0), cv2.Sobel(b2, cv2.CV_32F, 0, 1)))
    yy, xx = np.indices(g.shape); f += [xx / size * 255., yy / size * 255.]
    return np.stack(f, -1).reshape(-1, len(f)).astype(np.float32)


def run_rf(cfg, seed, out_dir: Path):
    from sklearn.ensemble import RandomForestClassifier
    busi = D.load_busi(); X, Y, V, lbs = D.prepare(busi, cfg['size'])
    S = {k: busi.idx(k) for k in ('train', 'val', 'test')}
    rng = np.random.default_rng(seed); size = cfg['size']
    xs, ys = [], []
    t0 = time.perf_counter()
    for i in S['train']:
        F_, lab, val = _rf_features(X[i], size), Y[i].ravel(), V[i].ravel()
        for c in (0, 1):
            el = np.flatnonzero((lab == c) & val)
            if len(el):
                pick = rng.choice(el, min(cfg.get('rf_pixels', 200), len(el)), replace=False)
                xs.append(F_[pick]); ys.append(lab[pick])
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    prob = lambda rf, ids: np.stack([rf.predict_proba(_rf_features(X[i], size))[:, 1].reshape(size, size) * V[i] for i in ids])
    best, best_score = None, -1
    for hp in [dict(max_depth=8, min_samples_leaf=8), dict(max_depth=13, min_samples_leaf=3), dict(max_depth=None, min_samples_leaf=5)]:
        rf = RandomForestClassifier(n_estimators=cfg.get('rf_trees', 100), n_jobs=-1, random_state=seed, **hp).fit(xs, ys)
        score = _dice_les(prob(rf, S['val']) >= 0.5, Y[S['val']])
        if score > best_score:
            best, best_score, best_rf = hp, score, rf
    probs = {p: prob(best_rf, S[p]) for p in ('val', 'test')}
    meta = {'config': dict(cfg, **{k: v for k, v in best.items()}), 'seed': seed, 'params': 0,
            'train_time_s': time.perf_counter() - t0, 'latency': None, 'epochs_run': 0}
    return _save(out_dir, S, probs, meta, busi, lbs)


def run_yolo(cfg, seed, out_dir: Path, device=None):
    try:   # magasins de certificats de l'OS (proxys / antivirus inspectant TLS)
        import truststore; truststore.inject_into_ssl()
    except ImportError:
        pass
    os.environ.setdefault('YOLO_CONFIG_DIR', str(out_dir / 'ultralytics_config'))
    from ultralytics import YOLO
    import yaml
    from PIL import Image
    busi = D.load_busi(); X, Y, V, lbs = D.prepare(busi, cfg['size'])
    S = {k: busi.idx(k) for k in ('train', 'val', 'test')}
    size = cfg['size']; work = out_dir / 'yolo_data'
    shutil.rmtree(work, ignore_errors=True)
    for split in ('train', 'val'):
        (work / 'images' / split).mkdir(parents=True); (work / 'labels' / split).mkdir(parents=True)
        for i in S[split]:
            Image.fromarray(X[i]).convert('RGB').save(work / 'images' / split / f'img_{i:05d}.png')
            contours, _ = cv2.findContours(Y[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            lines = ['0 ' + ' '.join(f'{v:.6f}' for v in ((c.reshape(-1, 2) + 0.5) / size).ravel())
                     for c in contours if len(c) >= 3 and cv2.contourArea(c) > 0]
            (work / 'labels' / split / f'img_{i:05d}.txt').write_text('\n'.join(lines), encoding='ascii')
    (work / 'data.yaml').write_text(yaml.safe_dump({'path': str(work.resolve()), 'train': 'images/train',
                                                    'val': 'images/val', 'names': {0: 'lesion'}}), encoding='utf-8')
    dev = device or (0 if __import__('torch').cuda.is_available() else 'cpu')
    set_seed(seed)
    model = YOLO('yolo11n-seg.pt' if cfg.get('pretrained', True) else 'yolo11n-seg.yaml')
    t0 = time.perf_counter()
    model.train(data=str(work / 'data.yaml'), epochs=cfg.get('epochs', 100), imgsz=size, batch=cfg.get('batch', 16),
                device=dev, project=str(out_dir), name='train', exist_ok=True, seed=seed, deterministic=True,
                patience=cfg.get('patience', 15), plots=False, verbose=False, workers=2, mosaic=0.0, fliplr=0.5,
                flipud=0.0, optimizer='AdamW', lr0=cfg.get('lr', 1e-3))
    best = YOLO(str(Path(model.trainer.save_dir) / 'weights' / 'best.pt'))

    def score_maps(ids):
        out = []
        for i in ids:
            r = best.predict(np.ascontiguousarray(np.repeat(X[i][:, :, None], 3, 2)), imgsz=size, conf=0.01,
                             retina_masks=True, verbose=False, device=dev, max_det=50)[0]
            m = np.zeros((size, size), np.float32)
            if r.masks is not None:
                for mk, cf in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.conf.cpu().numpy()):
                    mk = cv2.resize(mk.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
                    m[mk] = np.maximum(m[mk], cf)
            out.append(m * V[i])
        return np.stack(out)
    probs = {p: score_maps(S[p]) for p in ('val', 'test')}
    shutil.rmtree(work / 'images', ignore_errors=True)
    meta = {'config': cfg, 'seed': seed, 'params': sum(p.numel() for p in best.model.parameters()),
            'train_time_s': time.perf_counter() - t0, 'latency': None,
            'epochs_run': int(getattr(model.trainer, 'epoch', -1)) + 1}
    return _save(out_dir, S, probs, meta, busi, lbs)
