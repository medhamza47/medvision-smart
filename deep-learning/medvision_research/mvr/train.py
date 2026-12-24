"""Entraînement, prédiction et évaluation d'une configuration pour une graine.

Protocole (fiche du professeur) :
- partition figée (splits/partition_strict_v1.csv) ; réglages UNIQUEMENT sur la validation ;
- au plus `epochs` époques (défaut 100), arrêt précoce sur le Dice de validation (patience 15),
  restauration des meilleurs poids, ReduceLROnPlateau ; courbes perte/Dice train et validation ;
- évaluation dans les dimensions d'origine à trois points de fonctionnement :
    raw  : seuil 0,5, sans post-traitement ;
    thr  : seuil calibré sur la validation (Dice des images avec lésion) ;
    post : seuil + surface minimale calibrés sur la validation (Dice sur toutes les images, vide = 1) ;
  et, si la branche de classification existe, `gate` : masque vidé si p(lésion) < seuil calibré.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import data as D
from . import metrics as M
from .augment import augment
from .losses import Criterion
from .models import build_model, n_params

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)
MIN_AREA_FRAC = [0.0, 0.0005, 0.001, 0.0025, 0.005, 0.01]       # fraction de la surface de l'image d'origine


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to3(x):
    return x.expand(-1, 3, -1, -1)


@torch.no_grad()
def predict(model, X, V, device, batch=16, amp=False):
    """Probabilités (N,S,S) float32 et p(lésion) de la branche de classification (ou None)."""
    model.eval()
    probs, cls = [], []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device).float().div(255).unsqueeze(1)
        vb = torch.from_numpy(V[i:i + batch]).to(device).float().unsqueeze(1)
        with torch.autocast(device_type=device.type, enabled=amp):
            out = model(_to3(xb * vb))
        probs.append((torch.sigmoid(out['seg'].float()) * vb)[:, 0].cpu().numpy())
        if out['cls'] is not None:
            cls.append(torch.sigmoid(out['cls'].float()).cpu().numpy())
    return np.concatenate(probs), (np.concatenate(cls) if cls else None)


def fast_dice(prob, Y, V, lesion, thr=0.5):
    p = (prob >= thr) & V
    tp = (p & Y).sum((1, 2)); s = p.sum((1, 2)) + Y.sum((1, 2))
    d = np.where(s > 0, 2 * tp / np.maximum(s, 1), np.nan)
    return float(np.nanmean(d[lesion])) if lesion.any() else float('nan')


def train_one(cfg, seed, out_dir: Path, device=None, log=print):
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    amp = device.type == 'cuda' and cfg.get('amp', True)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    busi = D.load_busi()
    size = cfg['size']
    X, Y, V, lbs = D.prepare(busi, size)
    S = {k: busi.idx(k) for k in ('train', 'val', 'test')}
    lesion = busi.has_lesion
    Xtr = torch.from_numpy(X[S['train']]).to(device)
    Ytr = torch.from_numpy(Y[S['train']]).to(device)
    Vtr = torch.from_numpy(V[S['train']]).to(device)
    model = build_model(cfg).to(device)
    crit = Criterion(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get('lr', 1e-3), weight_decay=cfg.get('wd', 1e-4))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=cfg.get('lr_patience', 5))
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    batch, epochs, patience = cfg.get('batch', 16), cfg.get('epochs', 100), cfg.get('patience', 15)
    gen = torch.Generator().manual_seed(seed)
    hist, best, best_state, bad = [], (-1.0, float('inf')), None, 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        tl, tn, tp_, ts_ = 0.0, 0, 0.0, 0.0
        for i in range(0, len(perm), batch):
            ix = perm[i:i + batch].to(device)
            xb = Xtr[ix].float().div(255).unsqueeze(1); yb = Ytr[ix].float().unsqueeze(1); vb = Vtr[ix].float().unsqueeze(1)
            if cfg.get('augment', True):
                xb, yb, vb = augment(xb, yb, vb)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(_to3(xb))
            out = {k: (v.float() if torch.is_tensor(v) else ([t.float() for t in v] if isinstance(v, list) else v))
                   for k, v in out.items()}
            loss, _ = crit(out, yb, vb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(ix); tn += len(ix)
            with torch.no_grad():
                p = (torch.sigmoid(out['seg']) >= 0.5).float() * vb
                tp_ += (p * yb).sum().item(); ts_ += (p.sum() + yb.sum()).item()
        # validation (résolution réseau, région valide)
        pv, _ = predict(model, X[S['val']], V[S['val']], device, batch, amp)
        with torch.no_grad():
            model.eval()
            vl = 0.0
            for i in range(0, len(S['val']), batch):
                ids = S['val'][i:i + batch]
                xb = torch.from_numpy(X[ids]).to(device).float().div(255).unsqueeze(1)
                yb = torch.from_numpy(Y[ids]).to(device).float().unsqueeze(1)
                vb = torch.from_numpy(V[ids]).to(device).float().unsqueeze(1)
                with torch.autocast(device_type=device.type, enabled=amp):
                    o = model(_to3(xb))
                o = {k: (v.float() if torch.is_tensor(v) else v) for k, v in o.items()}
                vl += crit(o, yb, vb)[0].item() * len(ids)
        vl /= len(S['val'])
        vd = fast_dice(pv, Y[S['val']], V[S['val']], lesion[S['val']])
        hist.append({'epoch': ep, 'train_loss': tl / tn, 'train_dice': 2 * tp_ / max(ts_, 1), 'val_loss': vl,
                     'val_dice': vd, 'lr': opt.param_groups[0]['lr']})
        log(f'  ep {ep:3d} | train {tl / tn:.4f} dice {hist[-1]["train_dice"]:.3f} | val {vl:.4f} dice {vd:.3f}')
        sched.step(vd)
        if (vd, -vl) > (best[0], -best[1]):
            best, bad = (vd, vl), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()}, out_dir / 'best_weights.pt')
    pd.DataFrame(hist).to_csv(out_dir / 'history.csv', index=False)
    probs, cls = {}, {}
    for part in ('val', 'test'):
        probs[part], cls[part] = predict(model, X[S[part]], V[S[part]], device, batch, amp)
    np.savez_compressed(out_dir / 'predictions.npz',
                        **{f'{p}_prob': (probs[p] * 255).round().astype(np.uint8) for p in probs},
                        **{f'{p}_cls': cls[p] for p in cls if cls[p] is not None},
                        **{f'{p}_idx': S[p] for p in S})
    lat = measure_latency(model, busi, S['val'], size, device, amp)
    meta = {'config': cfg, 'seed': seed, 'device': str(device), 'amp': amp, 'params': n_params(model),
            'epochs_run': len(hist), 'best_epoch': int(np.argmax([h['val_dice'] for h in hist]) + 1),
            'best_val_dice_net': best[0], 'train_time_s': train_time, 'latency': lat,
            'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None}
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, default=float), encoding='utf-8')
    evaluate_run(out_dir, busi=busi, lbs=lbs, log=log)
    return out_dir


@torch.no_grad()
def measure_latency(model, busi, ids, size, device, amp, n=30):
    """Latence d'inférence de bout en bout pour une image d'origine : letterbox + réseau + retour à la taille d'origine."""
    model.eval()
    ids = list(ids[:n])
    def one(i):
        img = busi.images[i]
        lb = D.letterbox_params(*img.shape, size)
        x = torch.from_numpy(D.letterbox_image(img, lb)).to(device).float().div(255)[None, None]
        with torch.autocast(device_type=device.type, enabled=amp):
            p = torch.sigmoid(model(_to3(x))['seg'].float())[0, 0]
        if device.type == 'cuda':
            torch.cuda.synchronize()
        return D.to_original(p.cpu().numpy(), lb)
    for i in ids[:3]:
        one(i)
    t = []
    for i in ids:
        s = time.perf_counter(); one(i); t.append(1000 * (time.perf_counter() - s))
    return {'median_ms': float(np.median(t)), 'p95_ms': float(np.percentile(t, 95)), 'n': len(t),
            'device': str(device), 'threads': torch.get_num_threads()}


# --------------------------------------------------------------------------- évaluation
def original_probs(prob_net, idx, lbs):
    return [D.to_original(p.astype(np.float32) / (255.0 if p.dtype == np.uint8 else 1.0), lbs[i]) for p, i in zip(prob_net, idx)]


def eval_masks(probs, masks, thr, min_frac, gate=None):
    rows = []
    for k, (p, m) in enumerate(zip(probs, masks)):
        pred = M.remove_small(p >= thr, int(min_frac * m.size))
        if gate is not None and not gate[k]:
            pred = np.zeros_like(pred)
        rows.append(M.image_metrics(pred, m))
    return pd.DataFrame(rows)


def _dice_quick(probs, masks, thr, min_frac, lesion_only):
    vals = []
    for p, m in zip(probs, masks):
        pred = M.remove_small(p >= thr, int(min_frac * m.size))
        if m.any():
            tp = (pred & m).sum(); vals.append(2 * tp / (pred.sum() + m.sum()))
        elif not lesion_only:
            vals.append(float(not pred.any()))
    return float(np.mean(vals))


def calibrate(probs, masks):
    """Choix sur la validation : seuil (Dice lésions) puis seuil + surface minimale (Dice toutes images)."""
    thr = max(THRESHOLDS, key=lambda t: (_dice_quick(probs, masks, t, 0.0, True), -abs(t - 0.5)))
    post = max(((t, a) for t in THRESHOLDS for a in MIN_AREA_FRAC),
               key=lambda ta: (_dice_quick(probs, masks, ta[0], ta[1], False), -ta[1], -abs(ta[0] - 0.5)))
    return float(thr), (float(post[0]), float(post[1]))


def evaluate_run(run_dir: Path, busi=None, lbs=None, log=print):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / 'meta.json').read_text(encoding='utf-8'))
    busi = busi or D.load_busi()
    size = meta['config']['size']
    if lbs is None:
        lbs = [D.letterbox_params(*im.shape, size) for im in busi.images]
    z = np.load(run_dir / 'predictions.npz')
    P = {p: original_probs(z[f'{p}_prob'], z[f'{p}_idx'], lbs) for p in ('val', 'test')}
    Mk = {p: [busi.masks[i] for i in z[f'{p}_idx']] for p in ('val', 'test')}
    thr, (pthr, pfrac) = calibrate(P['val'], Mk['val'])
    points = {'raw': (0.5, 0.0, None), 'thr': (thr, 0.0, None), 'post': (pthr, pfrac, None)}
    if 'val_cls' in z.files:
        vy = np.array([m.any() for m in Mk['val']])
        gthr = max(THRESHOLDS, key=lambda g: (_gate_score(P['val'], Mk['val'], z['val_cls'] >= g, pthr, pfrac), -abs(g - 0.5)))
        points['gate'] = (pthr, pfrac, z['test_cls'] >= gthr)
        meta['gate_threshold'] = float(gthr)
    summary = {}
    ids = busi.df.id.to_numpy()
    for name, (t, a, gate) in points.items():
        per = eval_masks(P['test'], Mk['test'], t, a, gate)
        per.insert(0, 'id', ids[z['test_idx']])
        per.insert(1, 'classe', busi.df.classe.to_numpy()[z['test_idx']])
        per.insert(2, 'group', busi.df.group.to_numpy()[z['test_idx']])
        per.to_csv(run_dir / f'test_per_image_{name}.csv', index=False)
        s = M.summarize(per); s.update(threshold=t, min_area_frac=a)
        if name in ('raw', 'post'):
            ap = M.average_precision([M.instance_matrix(p, t, int(a * m.size), m) for p, m in zip(P['test'], Mk['test'])], None)
            s.update(ap)
        summary[name] = s
    # courbe sensibilité image / fausses alarmes (surface minimale fixée à celle du point 'post')
    curve = []
    for part in ('val', 'test'):
        for t in THRESHOLDS:
            det, fa, dice = [], [], []
            for p, m in zip(P[part], Mk[part]):
                pred = M.remove_small(p >= t, int(pfrac * m.size))
                if m.any():
                    det.append(pred.any()); dice.append(2 * (pred & m).sum() / (pred.sum() + m.sum()))
                else:
                    fa.append(pred.any())
            curve.append({'split': part, 'threshold': t, 'sensitivity': float(np.mean(det)),
                          'fa_rate': float(np.mean(fa)) if fa else float('nan'), 'dice': float(np.mean(dice))})
    pd.DataFrame(curve).to_csv(run_dir / 'sens_fa_curve.csv', index=False)
    meta['calibration'] = {'thr': thr, 'post_thr': pthr, 'post_min_area_frac': pfrac}
    meta['summary'] = summary
    # résumé VALIDATION (point 'post') : seul critère autorisé pour choisir tau, K, lambda, mu, résolution...
    meta['val_summary'] = M.summarize(eval_masks(P['val'], Mk['val'], pthr, pfrac))
    (run_dir / 'meta.json').write_text(json.dumps(meta, indent=2, default=float), encoding='utf-8')
    s = summary['post']
    log(f'  TEST post : Dice {s["Dice"]:.3f} | HD95 {s["HD95"]:.1f}px | sens {s["Sensitivity_img"]:.2f} | '
        f'FA {s["FA_count"]}/{s["n_normal"]} | (raw Dice {summary["raw"]["Dice"]:.3f}, FA {summary["raw"]["FA_count"]})')
    return summary


def _gate_score(probs, masks, gate, thr, frac):
    vals = []
    for p, m, g in zip(probs, masks, gate):
        pred = M.remove_small(p >= thr, int(frac * m.size)) if g else np.zeros(m.shape, bool)
        vals.append(2 * (pred & m).sum() / (pred.sum() + m.sum()) if m.any() else float(not pred.any()))
    return float(np.mean(vals))
