"""Bibliothèque commune aux expériences de l'article (révision demandée par le professeur).

Reprend À L'IDENTIQUE le prétraitement, les modèles, la perte, l'augmentation et la boucle
d'entraînement du notebook MedVision_Etape1_SAI3.ipynb, mais paramétrés par la graine,
la résolution et le modèle, afin de lancer plusieurs graines, une ablation à taille égale,
une résolution 256 et des variantes pré-entraînées sur LES MÊMES PARTITIONS (partitions.csv).
"""
import copy
import hashlib
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ICI = Path(__file__).resolve().parent
CACHE = ICI / 'cache'
RUNS = ICI / 'runs'
BUSI = Path(os.environ.get('BUSI_DIR', Path.home() / '.cache/kagglehub/datasets/aryashah2k/'
                           'breast-ultrasound-images-dataset/versions/1/Dataset_BUSI_with_GT'))
BATCH = 16
cv2.setNumThreads(1)


def reference_run():
    """Dossier du run de référence du notebook (profil standard) : partitions et hyperparamètres."""
    runs = sorted((ICI.parent / 'medvision_resultats').glob('standard_*'))
    if not runs:
        raise FileNotFoundError('Exécuter d\'abord le notebook (profil standard).')
    return runs[-1]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------- données (identique au notebook)
def load_record(image_path, mask_paths, size):
    with Image.open(image_path) as file:
        original = file.convert('RGB')
    width, height = original.size
    image = np.asarray(original.resize((size, size), Image.Resampling.BILINEAR))
    mask = np.zeros((height, width), dtype=bool)
    for path in mask_paths:
        with Image.open(path) as file:
            part = file.convert('L')
        if part.size != original.size:
            part = part.resize(original.size, Image.Resampling.NEAREST)
        mask |= np.asarray(part) > 127
    resized = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    resized_mask = resized >= 0.5
    if mask.any() and not resized_mask.any():
        resized_mask.flat[resized.argmax()] = True
    return image, resized_mask.astype(np.uint8)


def load_data(size):
    """Renvoie (df, X, Y) dans l'ordre de partitions.csv du run de référence (cache npz)."""
    df = pd.read_csv(reference_run() / 'partitions.csv', encoding='utf-8-sig')
    CACHE.mkdir(exist_ok=True)
    cache = CACHE / f'busi_{size}.npz'
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        assert list(data['ids']) == df.id.tolist()
        return df, data['X'], data['Y']
    X, Y = [], []
    for rid in df.id:
        image_path = BUSI / rid
        stem = image_path.stem
        masks = sorted(p for p in image_path.parent.iterdir()
                       if '_mask' in p.stem and p.stem.split('_mask', 1)[0] == stem)
        x, y = load_record(image_path, masks, size)
        X.append(x)
        Y.append(y)
    X, Y = np.stack(X), np.stack(Y)
    np.savez_compressed(cache, X=X, Y=Y, ids=np.array(df.id.tolist(), dtype=object))
    return df, X, Y


def splits(df):
    return {k: np.flatnonzero(df.split.to_numpy() == k) for k in ('train', 'val', 'test')}


# ----------------------------------------------------------------- métriques (identiques au notebook)
def batch_metrics(Y, P):
    Y = Y.astype(bool); P = P.astype(bool)
    tp = (Y & P).sum((1, 2)).astype(float); fp = ((~Y) & P).sum((1, 2)).astype(float)
    fn = (Y & ~P).sum((1, 2)).astype(float); tn = ((~Y) & (~P)).sum((1, 2)).astype(float)
    d, u = 2 * tp + fp + fn, tp + fp + fn
    return pd.DataFrame({'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                         'Dice': np.where(d > 0, 2 * tp / np.maximum(d, 1), np.nan),
                         'IoU': np.where(u > 0, tp / np.maximum(u, 1), np.nan),
                         'Precision': tp / np.maximum(tp + fp, 1),
                         'Recall': np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan),
                         'Accuracy': (tp + tn) / (tp + fp + fn + tn),
                         'gt_area': Y.sum((1, 2)), 'pred_area': P.sum((1, 2))})


def instances_from_prob(prob, thr=0.5):
    n, lab = cv2.connectedComponents((prob >= thr).astype(np.uint8), connectivity=8)
    return [(lab == k, float(prob[lab == k].mean())) for k in range(1, n)]


def gt_instances(y):
    n, lab = cv2.connectedComponents(y.astype(np.uint8), connectivity=8)
    return [lab == k for k in range(1, n)]


def mask_map(pred_list, gt_list, thresholds=np.arange(0.5, 1.0, 0.05)):
    n_gt = sum(len(g) for g in gt_list)
    if n_gt == 0:
        return {'mAP50': np.nan, 'mAP50-95': np.nan}
    cand, ious = [], {}
    for i, (pi, gi) in enumerate(zip(pred_list, gt_list)):
        M = np.zeros((len(pi), len(gi)))
        for j, (pm, s) in enumerate(pi):
            cand.append((s, i, j))
            for k, gm in enumerate(gi):
                u = (pm | gm).sum(); M[j, k] = (pm & gm).sum() / u if u else 0.0
        ious[i] = M
    cand.sort(key=lambda t: -t[0]); aps = []
    for t in thresholds:
        used = {i: np.zeros(len(g), bool) for i, g in enumerate(gt_list)}; tpv = []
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
        rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-9)
        mpre = np.maximum.accumulate(prec[::-1])[::-1]
        idx = np.searchsorted(rec, np.linspace(0, 1, 101), side='left')
        aps.append(float(np.mean([mpre[k] if k < len(mpre) else 0.0 for k in idx])))
    return {'mAP50': aps[0], 'mAP50-95': float(np.mean(aps))}


def postprocess(masks, min_area):
    out = np.zeros(masks.shape, dtype=bool)
    for i, m in enumerate(masks):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        out[i] = keep[lab]
    return out


# ----------------------------------------------------------------- réseaux (identiques au notebook)
def cbr(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


def double_conv(a, b):
    return nn.Sequential(cbr(a, b), cbr(b, b))


class SimpleCNN(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.e1, self.e2, self.e3 = cbr(3, base), cbr(base, base * 2), cbr(base * 2, base * 4)
        self.d2, self.d1 = cbr(base * 4, base * 2), cbr(base * 2, base); self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x = self.e1(x); x = self.e2(F.max_pool2d(x, 2)); x = self.e3(F.max_pool2d(x, 2))
        x = self.d2(F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False))
        x = self.d1(F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False))
        return self.out(x)


class UNet(nn.Module):
    def __init__(self, base=16, depth=4):
        super().__init__(); ch = [base * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList([double_conv(3 if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2) for i in range(depth - 1, 0, -1)])
        self.dec = nn.ModuleList([double_conv(ch[i - 1] * 2, ch[i - 1]) for i in range(depth - 1, 0, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        feats = []; h = x
        for i, e in enumerate(self.enc):
            h = e(h if i == 0 else F.max_pool2d(h, 2)); feats.append(h)
        h = feats[-1]
        for u, d, skip in zip(self.up, self.dec, reversed(feats[:-1])):
            h = d(torch.cat([u(h), skip], 1))
        return self.out(h)


class UNetPP(nn.Module):
    def __init__(self, base=16, depth=4):
        super().__init__(); ch = [base * 2 ** i for i in range(depth)]; self.depth = depth
        self.enc = nn.ModuleList([double_conv(3 if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        self.up, self.nodes = nn.ModuleDict(), nn.ModuleDict()
        for j in range(1, depth):
            for i in range(depth - j):
                self.up[f'{i}_{j}'] = nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2)
                self.nodes[f'{i}_{j}'] = double_conv(ch[i] * (j + 1), ch[i])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        X = {}; h = x
        for i, e in enumerate(self.enc):
            h = e(h if i == 0 else F.max_pool2d(h, 2)); X[(i, 0)] = h
        for j in range(1, self.depth):
            for i in range(self.depth - j):
                u = self.up[f'{i}_{j}'](X[(i + 1, j - 1)])
                X[(i, j)] = self.nodes[f'{i}_{j}'](torch.cat([X[(i, k)] for k in range(j)] + [u], 1))
        return self.out(X[(0, self.depth - 1)])


class ImageNetNorm(nn.Module):
    """Enveloppe d'un réseau smp : l'entrée reste /255 (comme le notebook), normalisation ImageNet interne."""
    def __init__(self, net):
        super().__init__(); self.net = net
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def make_smp(arch, encoder, pretrained):
    import segmentation_models_pytorch as smp
    cls = {'unet': smp.Unet, 'unetpp': smp.UnetPlusPlus}[arch]
    return ImageNetNorm(cls(encoder, encoder_weights='imagenet' if pretrained else None, classes=1))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def soft_dice_loss(o, y):
    p = torch.sigmoid(o); inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()


def make_loss(kind):
    bce = nn.BCEWithLogitsLoss()

    def f(o, y):
        if kind == 'dice':
            return soft_dice_loss(o, y)
        loss = bce(o, y)
        if kind == 'bce_dice':
            loss = loss + soft_dice_loss(o, y)
        return loss
    return f


def augment(x, y):
    B = x.shape[0]; f = torch.rand(B) < 0.5
    x = torch.where(f[:, None, None, None], x.flip(3), x); y = torch.where(f[:, None, None, None], y.flip(3), y)
    a = 1 + 0.2 * (torch.rand(B, 1, 1, 1) * 2 - 1); b = 0.1 * (torch.rand(B, 1, 1, 1) * 2 - 1)
    return (x * a + b).clamp(0, 1), y


@torch.no_grad()
def torch_prob(model, X, bs=BATCH):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).permute(0, 3, 1, 2).float().div(255)
        out.append(torch.sigmoid(model(xb)).numpy()[:, 0])
    return np.concatenate(out)


def train_net(model, hp, data, seed, epochs, patience, log=print):
    """Boucle identique au notebook : AdamW, wd 1e-4, augmentation, arrêt précoce sur Dice val."""
    Xtr, Ytr, Xva, Yva = data
    les_va = Yva.reshape(len(Yva), -1).max(1) > 0
    Xtr_t = torch.from_numpy(Xtr).permute(0, 3, 1, 2).contiguous()
    Ytr_t = torch.from_numpy(Ytr[:, None]).float()
    Xva_t, Yva_t = torch.from_numpy(Xva).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(Yva[:, None]).float()
    lf = make_loss(hp['loss'])
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    best_d, best_loss, best_state, bad, hist = -1.0, float('inf'), None, 0, []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train(); perm = torch.randperm(len(Xtr_t), generator=g); losses = []
        for i in range(0, len(perm), BATCH):
            ix = perm[i:i + BATCH]
            xb = Xtr_t[ix].float().div(255); yb = Ytr_t[ix]; xb, yb = augment(xb, yb)
            opt.zero_grad(set_to_none=True); loss = lf(model(xb), yb); loss.backward(); opt.step()
            losses.append(loss.item())
        model.eval(); tot, P = 0.0, []
        with torch.no_grad():
            for i in range(0, len(Xva_t), BATCH):
                xb = Xva_t[i:i + BATCH].float().div(255); yb = Yva_t[i:i + BATCH]; o = model(xb)
                tot += lf(o, yb).item() * len(xb); P.append((torch.sigmoid(o) >= 0.5).numpy()[:, 0])
        vl = tot / len(Xva_t); vd = float(batch_metrics(Yva, np.concatenate(P)).Dice[les_va].mean())
        hist.append({'epoch': ep, 'train_loss': float(np.mean(losses)), 'val_loss': vl, 'val_dice': vd})
        log(f'  epoch {ep:3d} train {hist[-1]["train_loss"]:.4f} val {vl:.4f} dice {vd:.4f}')
        if vd > best_d or (vd == best_d and vl < best_loss):
            best_d, best_loss, bad = vd, vl, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, hist, train_time, best_d


def latency_ms(predict_one, X, n=24, seed=42):
    predict_one(X[:1])
    ids = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    times = []
    for i in ids:
        t = time.perf_counter(); predict_one(X[i:i + 1]); times.append(1000 * (time.perf_counter() - t))
    return float(np.mean(times)), float(np.std(times))


def save_run(name, payload, meta):
    RUNS.mkdir(exist_ok=True)
    np.savez_compressed(RUNS / f'{name}.npz', **payload)
    (RUNS / f'{name}.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float), encoding='utf-8')
