"""Fonctions de perte (fiche du professeur §2.1 et §3).

Toutes prennent les logits de segmentation `z` (B,1,H,W), la cible `y` (B,1,H,W) dans {0,1} et un masque
`valid` (B,1,H,W) qui exclut le padding du letterbox. Les sommes par image se font sur les pixels valides.

- bce            : entropie croisée binaire moyennée sur les pixels valides de toutes les images ;
- dice           : 1 - Dice doux par image (lissage 1), moyenné sur le lot ;
- focal          : perte focale (gamma=2, alpha=0.25) ;
- tversky        : 1 - (TP+e)/(TP + a FP + b FN + e) par image ;
- focal_tversky  : (1 - TI)^gamma, gamma = 0.75 (Abraham & Khan, 2019) ;
- tversky adaptative : b_i = 0.5 + 0.3 exp(-r_i / tau), a_i = 1 - b_i, r_i = surface relative de la lésion ;
- hard negative mining (HN) : moyenne de -log(1 - p) sur les K % de pixels les plus probables de chaque
  image NORMALE (forme stable : softplus(z)) ; nul si le lot ne contient pas d'image normale ;
- cls : BCE sur la présence de lésion (branche auxiliaire).

Perte ARA : L = BCE(toutes images) + Tversky_adapt(images positives) + lambda * HN(images normales) + mu * cls.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1.0


def _sum(x, valid):
    return (x * valid).sum((1, 2, 3))


def bce(z, y, valid):
    loss = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def soft_counts(z, y, valid):
    p = torch.sigmoid(z)
    tp = _sum(p * y, valid); fp = _sum(p * (1 - y), valid); fn = _sum((1 - p) * y, valid)
    return tp, fp, fn


def dice_loss(z, y, valid):
    tp, fp, fn = soft_counts(z, y, valid)
    return (1 - (2 * tp + EPS) / (2 * tp + fp + fn + EPS)).mean()


def focal_loss(z, y, valid, gamma=2.0, alpha=0.25):
    ce = F.binary_cross_entropy_with_logits(z, y, reduction='none')
    p = torch.sigmoid(z)
    pt = p * y + (1 - p) * (1 - y)
    a = alpha * y + (1 - alpha) * (1 - y)
    loss = a * (1 - pt) ** gamma * ce
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def tversky_index(z, y, valid, alpha, beta):
    tp, fp, fn = soft_counts(z, y, valid)
    return (tp + EPS) / (tp + alpha * fp + beta * fn + EPS)


def tversky_loss(z, y, valid, alpha=0.5, beta=0.5, subset=None):
    ti = tversky_index(z, y, valid, alpha, beta)
    if subset is not None:
        if subset.sum() == 0:
            return z.sum() * 0
        ti = ti[subset]
    return (1 - ti).mean()


def focal_tversky_loss(z, y, valid, alpha=0.3, beta=0.7, gamma=0.75):
    return ((1 - tversky_index(z, y, valid, alpha, beta)).clamp_min(0) ** gamma).mean()


def adaptive_betas(y, valid, tau):
    r = _sum(y, valid) / valid.sum((1, 2, 3)).clamp_min(1)          # surface relative de la lésion
    beta = 0.5 + 0.3 * torch.exp(-r / tau)
    return 1 - beta, beta, r


def adaptive_tversky_loss(z, y, valid, tau, subset):
    if subset.sum() == 0:
        return z.sum() * 0
    a, b, _ = adaptive_betas(y, valid, tau)
    tp, fp, fn = soft_counts(z, y, valid)
    ti = (tp + EPS) / (tp + a * fp + b * fn + EPS)
    return (1 - ti[subset]).mean()


def hard_negative_loss(z, valid, normal, k_frac):
    """-1/K sum_{TopK} log(1 - p_j) = mean softplus(z_j) sur les K % de pixels valides les plus probables."""
    if normal.sum() == 0:
        return z.sum() * 0
    losses = []
    for zi, vi in zip(z[normal], valid[normal]):
        v = zi[vi > 0]
        k = max(1, int(round(k_frac * v.numel())))
        top = torch.topk(v, k).values
        losses.append(F.softplus(top).mean())
    return torch.stack(losses).mean()


class Criterion:
    """Construit la perte à partir de la configuration (clé 'loss' + paramètres)."""

    def __init__(self, cfg):
        self.name = cfg['loss']
        self.alpha, self.beta = cfg.get('tversky_ab', (0.5, 0.5))
        self.tau = cfg.get('tau', 0.05)
        self.lam = cfg.get('hn_lambda', 0.0)
        self.k = cfg.get('hn_k', 0.05)
        self.mu = cfg.get('cls_mu', 0.0)
        self.adaptive = cfg.get('adaptive', False)

    def __call__(self, out, y, valid):
        z = out['seg']
        positive = y.flatten(1).amax(1) > 0
        normal = ~positive
        terms = {}
        if self.name == 'bce':
            terms['bce'] = bce(z, y, valid)
        elif self.name == 'dice':
            terms['dice'] = dice_loss(z, y, valid)
        elif self.name == 'bce_dice':
            terms['bce'] = bce(z, y, valid); terms['dice'] = dice_loss(z, y, valid)
        elif self.name == 'focal':
            terms['focal'] = focal_loss(z, y, valid)
        elif self.name == 'tversky':
            terms['tversky'] = tversky_loss(z, y, valid, self.alpha, self.beta)
        elif self.name == 'focal_tversky':
            terms['focal_tversky'] = focal_tversky_loss(z, y, valid, self.alpha, self.beta)
        elif self.name == 'ara':
            # BCE sur toutes les images + Tversky (fixe ou adaptative) sur les images positives
            terms['bce'] = bce(z, y, valid)
            if self.adaptive:
                terms['tversky'] = adaptive_tversky_loss(z, y, valid, self.tau, positive)
            else:
                terms['tversky'] = tversky_loss(z, y, valid, self.alpha, self.beta, subset=positive)
            if self.lam > 0:
                terms['hn'] = self.lam * hard_negative_loss(z, valid, normal, self.k)
            if self.mu > 0 and out.get('cls') is not None:
                terms['cls'] = self.mu * F.binary_cross_entropy_with_logits(out['cls'], positive.float())
        else:
            raise ValueError(self.name)
        if 'ds' in out:   # supervision profonde éventuelle : même perte sur les sorties intermédiaires
            for zz in out['ds']:
                terms['ds'] = terms.get('ds', 0) + 0.5 * bce(zz, y, valid) / len(out['ds'])
        total = sum(terms.values())
        return total, {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in terms.items()}
