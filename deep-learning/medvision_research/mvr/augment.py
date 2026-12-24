"""Augmentations réalistes pour l'échographie, appliquées par lot sur le périphérique (GPU/CPU).

Géométrie (même transformation pour image, masque et région valide) : symétrie horizontale (p=0.5),
rotation +-10 degrés, échelle 0.9-1.1, translation +-5 %. Pas de symétrie verticale : la peau est toujours
en haut d'une échographie.
Intensité (image seule, à l'intérieur de la région valide) : contraste x[0.8, 1.2], luminosité +-0.08,
gamma [0.8, 1.25], bruit de speckle multiplicatif (sigma <= 0.08, p=0.5), flou 3x3 (p=0.2).
"""
import math

import torch
import torch.nn.functional as F


def augment(x, y, v, gen=None):
    """x : (B,1,S,S) dans [0,1] ; y, v : (B,1,S,S) dans {0,1}. Renvoie (x, y, v) augmentés."""
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    angle = (r(B) * 2 - 1) * math.radians(10)
    scale = 0.9 + 0.2 * r(B)
    tx, ty = (r(B) * 2 - 1) * 0.05 * 2, (r(B) * 2 - 1) * 0.05 * 2
    flip = torch.where(r(B) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    y = F.grid_sample(y, grid, mode='nearest', padding_mode='zeros', align_corners=False)
    v = F.grid_sample(v, grid, mode='nearest', padding_mode='zeros', align_corners=False)
    # intensité
    c = 0.8 + 0.4 * r(B, 1, 1, 1)
    b = (r(B, 1, 1, 1) * 2 - 1) * 0.08
    g = torch.exp((r(B, 1, 1, 1) * 2 - 1) * math.log(1.25))
    x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1) ** g
    noisy = r(B, 1, 1, 1) < 0.5
    sigma = 0.08 * r(B, 1, 1, 1)
    speckle = 1 + sigma * torch.randn(x.shape, device=dev, generator=gen)
    x = torch.where(noisy, x * speckle, x)
    blur = r(B, 1, 1, 1) < 0.2
    x = torch.where(blur, F.avg_pool2d(x, 3, 1, 1), x)
    return x.clamp(0, 1) * v, y, v
