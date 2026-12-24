"""Métriques calculées dans les DIMENSIONS D'ORIGINE (fiche §2.2).

Conventions (documentées dans l'article) :
- Dice, IoU, précision, rappel, HD95, ASSD : uniquement sur les images AVEC lésion.
  Si la prédiction est vide sur une image avec lésion : Dice = IoU = précision = rappel = 0,
  HD95 = ASSD = diagonale de l'image (pénalité maximale).
- Images normales : pas de Dice ; on mesure la fausse alarme (au moins un pixel prédit) et la surface
  faussement segmentée (en % de l'image).
- Niveau image : une image est « détectée » si au moins un pixel est prédit ; la lésion est « localisée »
  si Dice >= 0,5 ; elle est « manquée » si rappel < 0,1.
- HD95 et ASSD suivent la définition de MedPy : distances symétriques entre contours (connexité 8),
  95e centile et moyenne de l'union des deux ensembles de distances.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

STRUCT = np.ones((3, 3), bool)


def remove_small(mask, min_area):
    if min_area <= 0 or not mask.any():
        return mask
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def _surface(m):
    return m & ~binary_erosion(m, STRUCT, border_value=0)


def surface_distances(pred, gt):
    sp, sg = _surface(pred), _surface(gt)
    dt_g = distance_transform_edt(~sg)
    dt_p = distance_transform_edt(~sp)
    return np.concatenate([dt_g[sp], dt_p[sg]])


def image_metrics(pred, gt):
    """Métriques d'une image (masques booléens à la taille d'origine)."""
    h, w = gt.shape
    diag = float(np.hypot(h, w))
    pa, ga = int(pred.sum()), int(gt.sum())
    out = {'gt_area': ga, 'pred_area': pa, 'detected': pa > 0, 'has_lesion': ga > 0}
    if ga == 0:
        out.update(false_alarm=pa > 0, false_area_pct=100 * pa / gt.size)
        return out
    tp = int((pred & gt).sum()); fp = pa - tp; fn = ga - tp
    dice = 2 * tp / (2 * tp + fp + fn)
    out.update(Dice=dice, IoU=tp / (tp + fp + fn), Precision=tp / pa if pa else 0.0, Recall=tp / ga,
               hit=tp > 0, localized=dice >= 0.5, missed=(tp / ga) < 0.1, area_ratio=pa / ga,
               false_area_pct=100 * fp / gt.size)
    if pa == 0:
        out.update(HD95=diag, ASSD=diag)
    else:
        d = surface_distances(pred, gt)
        out.update(HD95=float(np.percentile(d, 95)), ASSD=float(d.mean()))
    if dice >= 0.7:
        cat = 'correct'
    elif out['missed']:
        cat = 'missed'
    elif pa < 0.7 * ga:
        cat = 'under-segmentation'
    elif pa > 1.3 * ga:
        cat = 'over-segmentation'
    else:
        cat = 'misplaced/irregular'
    out['category'] = cat
    return out


def instances(prob, thr, min_area=0):
    m = remove_small(prob >= thr, min_area)
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    return [(lab == k, float(prob[lab == k].mean())) for k in range(1, n)]


def gt_instances(gt):
    n, lab = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    return [lab == k for k in range(1, n)]


def instance_matrix(prob, thr, min_area, gt):
    """Instances prédites (composantes connexes du masque seuillé, score = probabilité moyenne) et matrice
    d'IoU avec les lésions de référence, calculées en une passe par histogramme conjoint des étiquettes."""
    m = remove_small(prob >= thr, min_area)
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    ng, glab = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(0), np.zeros((0, ng - 1))
    flat = lab.ravel()
    counts = np.bincount(flat, minlength=n)
    scores = np.bincount(flat, weights=prob.ravel().astype(np.float64), minlength=n)[1:] / counts[1:]
    joint = np.bincount(flat * ng + glab.ravel(), minlength=n * ng).reshape(n, ng)
    inter = joint[1:, 1:].astype(np.float64)
    union = counts[1:, None] + joint[:, 1:].sum(0)[None, :] - inter
    return scores, inter / np.maximum(union, 1)


def average_precision(pred_lists, gt_lists, thresholds=np.arange(0.5, 1.0, 0.05)):
    """AP de la classe lésion (interpolation 101 points). Instances = composantes connexes du masque seuillé,
    score = probabilité moyenne de la composante. Forme rapide : pred_lists = [(scores, matrice IoU)] avec
    gt_lists = None ; forme générale : listes de (masque, score) et de masques de référence."""
    if gt_lists is None:
        mats = list(pred_lists)
    else:
        mats = []
        for pi, gi in zip(pred_lists, gt_lists):
            M = np.zeros((len(pi), len(gi)))
            for j, (pm, s) in enumerate(pi):
                for k, gm in enumerate(gi):
                    u = (pm | gm).sum(); M[j, k] = (pm & gm).sum() / u if u else 0.0
            mats.append((np.array([s for _, s in pi]), M))
    n_gt = sum(M.shape[1] for _, M in mats)
    if n_gt == 0:
        return {'AP50': np.nan, 'AP50_95': np.nan}
    cand, ious = [], {}
    for i, (scores, M) in enumerate(mats):
        ious[i] = M
        cand.extend((float(s), i, j) for j, s in enumerate(scores))
    cand.sort(key=lambda t: -t[0])
    gt_lists = [range(M.shape[1]) for _, M in mats]
    aps = []
    for t in thresholds:
        used = {i: np.zeros(len(g), bool) for i, g in enumerate(gt_lists)}
        tpv = []
        for s, i, j in cand:
            M = ious[i]
            if M.shape[1] == 0:
                tpv.append(0); continue
            row = M[j].copy(); row[used[i]] = -1; k = int(row.argmax())
            if row[k] >= t:
                used[i][k] = True; tpv.append(1)
            else:
                tpv.append(0)
        if not tpv:
            aps.append(0.0); continue
        tpv = np.array(tpv); ctp = np.cumsum(tpv); cfp = np.cumsum(1 - tpv)
        rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
        mpre = np.maximum.accumulate(prec[::-1])[::-1]
        idx = np.searchsorted(rec, np.linspace(0, 1, 101), side='left')
        aps.append(float(np.mean([mpre[k] if k < len(mpre) else 0.0 for k in idx])))
    return {'AP50': aps[0], 'AP50_95': float(np.mean(aps))}


def summarize(per_image):
    """Agrège un DataFrame de métriques par image (images avec lésion / normales)."""
    les = per_image[per_image.has_lesion]
    nor = per_image[~per_image.has_lesion]
    return {
        'Dice': les.Dice.mean(), 'IoU': les.IoU.mean(), 'Precision': les.Precision.mean(), 'Recall': les.Recall.mean(),
        'HD95': les.HD95.mean(), 'ASSD': les.ASSD.mean(),
        'Sensitivity_img': les.detected.mean(), 'Specificity_img': 1 - nor.false_alarm.mean() if len(nor) else np.nan,
        'FA_rate': nor.false_alarm.mean() if len(nor) else np.nan, 'FA_count': int(nor.false_alarm.sum()) if len(nor) else 0,
        'n_normal': len(nor), 'n_lesion': len(les),
        'false_area_normal_pct': nor.false_area_pct.mean() if len(nor) else np.nan,
        'localized_rate': les.localized.mean(), 'missed_count': int(les.missed.sum()),
        'Dice_all_empty1': np.concatenate([les.Dice.to_numpy(), (~nor.false_alarm).astype(float).to_numpy()]).mean(),
    }
