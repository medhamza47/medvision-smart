"""Données BUSI : chargement à la taille d'origine, partition figée, letterbox (proportions + padding).

Conventions (fiche du professeur, §1.1) :
- l'image est redimensionnée en conservant ses proportions (côté le plus long = S), interpolation
  BILINÉAIRE, puis complétée par un padding centré jusqu'à S x S ;
- le masque subit la même transformation avec une interpolation au PLUS PROCHE VOISIN ;
- les prédictions sont ramenées aux dimensions ORIGINALES (retrait du padding puis redimensionnement
  bilinéaire des probabilités) avant tout calcul de métrique.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PKG = Path(__file__).resolve().parents[1]
DEFAULT_PARTITION = PKG / 'splits' / 'partition_strict_v1.csv'
CACHE = Path(os.environ.get('MVR_CACHE', PKG / 'cache'))
CLASSES = ('benign', 'malignant', 'normal')


def busi_dir() -> Path:
    """Dossier Dataset_BUSI_with_GT : variable BUSI_DIR, cache kagglehub, ou téléchargement kagglehub."""
    if os.environ.get('BUSI_DIR'):
        return Path(os.environ['BUSI_DIR'])
    candidates = [Path.home() / '.cache/kagglehub/datasets/aryashah2k/breast-ultrasound-images-dataset/versions/1',
                  Path('/kaggle/input/breast-ultrasound-images-dataset'), Path('/content/busi')]
    for c in candidates:
        for d in (c, c / 'Dataset_BUSI_with_GT'):
            if all((d / k).is_dir() for k in CLASSES):
                return d
    import kagglehub
    root = Path(kagglehub.dataset_download('aryashah2k/breast-ultrasound-images-dataset'))
    return root / 'Dataset_BUSI_with_GT' if (root / 'Dataset_BUSI_with_GT').is_dir() else root


def mask_paths(image_path: Path):
    stem = image_path.stem
    return sorted(p for p in image_path.parent.iterdir() if '_mask' in p.stem and p.stem.split('_mask', 1)[0] == stem)


@dataclass
class Busi:
    """Images en niveaux de gris et masques binaires, à leur taille d'origine, dans l'ordre de la partition."""
    df: pd.DataFrame          # id, classe, group, split
    images: list              # uint8 (H, W)
    masks: list               # bool (H, W)

    def idx(self, split):
        return np.flatnonzero(self.df.split.to_numpy() == split)

    @property
    def has_lesion(self):
        return np.array([m.any() for m in self.masks])


def current_partition() -> Path:
    """Partition active : variable MVR_PARTITION (plis de validation croisée, run.py --fold) ou partition figée."""
    return Path(os.environ.get('MVR_PARTITION') or DEFAULT_PARTITION)


def load_busi(partition: Path | None = None) -> Busi:
    df = pd.read_csv(partition or current_partition(), encoding='utf-8-sig')
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / 'busi_original.npz'
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z['ids']) == df.id.tolist():
            return Busi(df, list(z['images']), list(z['masks']))
    root = busi_dir()
    images, masks = [], []
    for rid in df.id:
        p = root / rid
        with Image.open(p) as f:
            gray = np.asarray(f.convert('L'))
        m = np.zeros(gray.shape, bool)
        for mp in mask_paths(p):
            with Image.open(mp) as f:
                part = f.convert('L')
            if part.size != (gray.shape[1], gray.shape[0]):
                part = part.resize((gray.shape[1], gray.shape[0]), Image.Resampling.NEAREST)
            m |= np.asarray(part) > 127
        images.append(gray)
        masks.append(m)
    np.savez_compressed(cache, ids=np.array(df.id.tolist(), dtype=object),
                        images=np.array(images, dtype=object), masks=np.array(masks, dtype=object))
    return Busi(df, images, masks)


# ------------------------------------------------------------------ letterbox
@dataclass(frozen=True)
class Letterbox:
    size: int
    h: int
    w: int
    nh: int
    nw: int
    top: int
    left: int


def letterbox_params(h, w, size) -> Letterbox:
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    return Letterbox(size, h, w, nh, nw, (size - nh) // 2, (size - nw) // 2)


def letterbox_image(img, lb: Letterbox):
    out = np.zeros((lb.size, lb.size), img.dtype)
    out[lb.top:lb.top + lb.nh, lb.left:lb.left + lb.nw] = cv2.resize(img, (lb.nw, lb.nh), interpolation=cv2.INTER_LINEAR)
    return out


def letterbox_mask(mask, lb: Letterbox):
    out = np.zeros((lb.size, lb.size), bool)
    out[lb.top:lb.top + lb.nh, lb.left:lb.left + lb.nw] = cv2.resize(
        mask.astype(np.uint8), (lb.nw, lb.nh), interpolation=cv2.INTER_NEAREST).astype(bool)
    return out


def valid_region(lb: Letterbox):
    v = np.zeros((lb.size, lb.size), bool)
    v[lb.top:lb.top + lb.nh, lb.left:lb.left + lb.nw] = True
    return v


def to_original(prob, lb: Letterbox):
    """Probabilités S x S -> dimensions d'origine (retrait du padding, bilinéaire)."""
    crop = prob[lb.top:lb.top + lb.nh, lb.left:lb.left + lb.nw].astype(np.float32)
    return cv2.resize(crop, (lb.w, lb.h), interpolation=cv2.INTER_LINEAR)


def prepare(busi: Busi, size: int):
    """Tableaux letterbox (N, S, S) : images uint8, masques bool, régions valides bool, paramètres."""
    cache = CACHE / f'busi_letterbox_{size}.npz'
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z['ids']) == busi.df.id.tolist():
            lbs = [Letterbox(*row) for row in z['lb']]
            return z['X'], z['Y'], z['V'], lbs
    lbs = [letterbox_params(*im.shape, size) for im in busi.images]
    X = np.stack([letterbox_image(im, lb) for im, lb in zip(busi.images, lbs)])
    Y = np.stack([letterbox_mask(m, lb) for m, lb in zip(busi.masks, lbs)])
    V = np.stack([valid_region(lb) for lb in lbs])
    np.savez_compressed(cache, X=X, Y=Y, V=V, ids=np.array(busi.df.id.tolist(), dtype=object),
                        lb=np.array([[lb.size, lb.h, lb.w, lb.nh, lb.nw, lb.top, lb.left] for lb in lbs]))
    return X, Y, V, lbs


def vanishing_report(busi: Busi, sizes=(96, 128, 256, 512)):
    """Lésions (composantes connexes) qui disparaissent ou fusionnent au redimensionnement au plus proche voisin."""
    rows = []
    for size in sizes:
        lost_images = lost_components = total_components = 0
        area_err = []
        for m in busi.masks:
            if not m.any():
                continue
            lb = letterbox_params(*m.shape, size)
            small = letterbox_mask(m, lb)
            n0 = cv2.connectedComponents(m.astype(np.uint8))[0] - 1
            n1 = cv2.connectedComponents(small.astype(np.uint8))[0] - 1
            total_components += n0
            lost_components += max(n0 - n1, 0)
            lost_images += int(not small.any())
            back = to_original(small.astype(np.float32), lb) >= 0.5
            area_err.append(abs(back.sum() - m.sum()) / m.sum())
        rows.append({'size': size, 'lesion_images_vanished': lost_images, 'components_lost': lost_components,
                     'components_total': total_components, 'median_area_error_pct': 100 * float(np.median(area_err)),
                     'p95_area_error_pct': 100 * float(np.percentile(area_err, 95))})
    return pd.DataFrame(rows)
