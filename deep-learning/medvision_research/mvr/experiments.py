"""Registre des expériences (plan de travail de la fiche du professeur, §6).

Chaque groupe renvoie une liste (nom, configuration). La résolution de travail R des groupes E2 à E6 est
choisie après E1 sur la VALIDATION (fonction `chosen_size`) ; elle peut être imposée par --size.
Les hyperparamètres d'ARA (tau, K, lambda, mu) sont choisis par E4 sur la validation (`tuned_ara`).
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = dict(arch='unetpp', base=32, depth=5, size=256, loss='bce_dice', lr=1e-3, wd=1e-4, batch=16,
            epochs=100, patience=15, augment=True)
TV_FIXED = (0.3, 0.7)          # Tversky fixe de référence (pénalise davantage les faux négatifs)
DEFAULT_ARA = dict(tau=0.05, hn_k=0.05, hn_lambda=1.0, cls_mu=0.5)


def cfg(**kw):
    c = dict(BASE); c.update(kw); return c


def _val_score(meta):
    v = meta.get('val_summary') or {}
    return v.get('Dice_all_empty1', float('-inf'))


def _metas(results: Path, group: str):
    for f in (results / group).glob('*/seed*/meta.json'):
        m = json.loads(f.read_text(encoding='utf-8'))
        if 'summary' in m:
            yield f.parts[-3], m


def chosen_size(results: Path, default=256):
    """Résolution retenue = meilleur score de validation de E1 (moyenne sur graines) ; à égalité, la plus petite."""
    scores = {}
    for name, m in _metas(results, 'E1_resolution'):
        scores.setdefault(m['config']['size'], []).append(_val_score(m))
    if not scores:
        return default
    return min(scores, key=lambda s: (-sum(scores[s]) / len(scores[s]), s))


def tuned_ara(results: Path):
    """tau, K, lambda, mu retenus sur la validation par E4 (valeurs par défaut si E4 n'a pas tourné)."""
    best = dict(DEFAULT_ARA)
    runs = list(_metas(results, 'E4_ara_tuning'))
    for key, prefix in [('tau', 'A_tau'), ('hn_k', 'B_k'), ('hn_lambda', 'B_lambda'), ('cls_mu', 'C_mu')]:
        cand = [(n, m) for n, m in runs if n.startswith(prefix)]
        if cand:
            n, m = max(cand, key=lambda nm: _val_score(nm[1]))
            best[key] = m['config'][key]
    return best


def groups(results: Path, size=None):
    R = size or chosen_size(results)
    batch = 4 if R >= 512 else 16          # U-Net++ 32 filtres en 512 px : lots de 4 pour tenir sur un T4 (16 Go)
    ara = tuned_ara(results)
    from .models import matched_unet_base
    g = {}
    g['E0_references'] = [('otsu', cfg(arch='otsu', size=R)), ('random_forest', cfg(arch='rf', size=R)),
                          ('yolo11n_seg_coco', cfg(arch='yolo', pretrained=True, size=R, lr=1e-3)),
                          ('yolo11n_seg_scratch', cfg(arch='yolo', pretrained=False, size=R, lr=1e-3))]
    g['E1_resolution'] = [(f'unetpp_{s}', cfg(size=s, batch=4 if s >= 512 else 16)) for s in (96, 128, 256, 512)]
    b_match = matched_unet_base(32)
    g['E2_capacity'] = [
        ('unetpp_b32', cfg(size=R, batch=batch)),
        (f'unet_b{b_match}_matched', cfg(arch='unet', base=b_match, size=R, batch=batch)),
        ('unet_b32', cfg(arch='unet', base=32, size=R, batch=batch)),
        ('cnn_b32', cfg(arch='cnn', base=32, size=R, batch=batch)),
    ]
    g['E2b_optimized'] = [(f'{a}_b{b}_lr{lr:g}', cfg(arch=a, base=b, lr=lr, size=R, batch=batch))
                          for a in ('unet', 'unetpp') for b in (16, 32) for lr in (3e-4, 1e-3)]
    g['E3_losses'] = [(n, cfg(size=R, batch=batch, **kw)) for n, kw in [
        ('bce', dict(loss='bce')), ('dice', dict(loss='dice')), ('bce_dice', dict(loss='bce_dice')),
        ('focal', dict(loss='focal')),
        ('tversky_0.5_0.5', dict(loss='tversky', tversky_ab=(0.5, 0.5))),
        ('tversky_0.7_0.3', dict(loss='tversky', tversky_ab=(0.7, 0.3))),
        ('tversky_0.3_0.7', dict(loss='tversky', tversky_ab=(0.3, 0.7))),
        ('focal_tversky', dict(loss='focal_tversky', tversky_ab=(0.3, 0.7)))]]
    ara_base = dict(size=R, batch=batch, loss='ara', tversky_ab=TV_FIXED)
    g['E4_ara_tuning'] = (
        [(f'A_tau{t:g}', cfg(**ara_base, adaptive=True, tau=t)) for t in (0.02, 0.05, 0.1)] +
        [(f'B_k{k:g}', cfg(**ara_base, hn_lambda=1.0, hn_k=k)) for k in (0.01, 0.05, 0.1, 1.0)] +
        [(f'B_lambda{l:g}', cfg(**ara_base, hn_lambda=l, hn_k=ara['hn_k'])) for l in (0.5, 2.0)] +
        [(f'C_mu{m:g}', cfg(**ara_base, aux_cls=True, cls_mu=m)) for m in (0.1, 0.5, 1.0)])
    A = dict(adaptive=True, tau=ara['tau'])
    B = dict(hn_lambda=ara['hn_lambda'], hn_k=ara['hn_k'])
    C = dict(aux_cls=True, cls_mu=ara['cls_mu'])
    g['E5_ablation'] = [
        ('U0_bce_dice', cfg(size=R, batch=batch)),
        ('U1_bce_tversky_fixed', cfg(**ara_base)),
        ('VA_adaptive', cfg(**ara_base, **A)),
        ('VB_hard_negative', cfg(**ara_base, **B)),
        ('VC_classification', cfg(**ara_base, **C)),
        ('VD_adaptive_hn', cfg(**ara_base, **A, **B)),
        ('ARA_full', cfg(**ara_base, **A, **B, **C)),
    ]
    g['E6_pretrained'] = [
        ('smp_unet_r34_imagenet', cfg(arch='smp_unet', encoder='resnet34', pretrained=True, lr=3e-4, size=R, batch=batch)),
        ('smp_unetpp_r34_imagenet', cfg(arch='smp_unetpp', encoder='resnet34', pretrained=True, lr=3e-4, size=R, batch=batch)),
        ('smp_unetpp_r34_imagenet_ARA', cfg(arch='smp_unetpp', encoder='resnet34', pretrained=True, lr=3e-4, **ara_base, **A, **B, **C)),
    ]
    return g, R, ara
