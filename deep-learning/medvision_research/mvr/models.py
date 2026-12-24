"""Réseaux : U-Net et U-Net++ (depuis zéro, largeur paramétrable), variantes à encodeur pré-entraîné
(même encodeur ResNet pour U-Net et U-Net++ via segmentation_models_pytorch), et branche auxiliaire de
classification (Global Average Pooling sur le goulot + couche linéaire) pour ARA-U-Net++ (§3.3).

Tous les modèles renvoient un dict {'seg': logits (B,1,H,W), 'cls': logit (B,) ou None}.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def cbr(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


def double_conv(a, b):
    return nn.Sequential(cbr(a, b), cbr(b, b))


class ClsHead(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(ch, 1))

    def forward(self, feat):
        return self.fc(F.adaptive_avg_pool2d(feat, 1).flatten(1)).squeeze(1)


class SimpleCNN(nn.Module):
    """Encodeur-décodeur sans connexions de saut (référence du notebook)."""
    def __init__(self, base=16, in_ch=3, aux_cls=False):
        super().__init__()
        self.e1, self.e2, self.e3 = cbr(in_ch, base), cbr(base, base * 2), cbr(base * 2, base * 4)
        self.d2, self.d1 = cbr(base * 4, base * 2), cbr(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)
        self.cls = ClsHead(base * 4) if aux_cls else None

    def forward(self, x):
        x = self.e1(x); x = self.e2(F.max_pool2d(x, 2)); b = self.e3(F.max_pool2d(x, 2))
        x = self.d2(F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=False))
        x = self.d1(F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False))
        return {'seg': self.out(x), 'cls': self.cls(b) if self.cls else None}


class UNet(nn.Module):
    def __init__(self, base=32, depth=5, in_ch=3, aux_cls=False):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList([double_conv(in_ch if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2) for i in range(depth - 1, 0, -1)])
        self.dec = nn.ModuleList([double_conv(ch[i - 1] * 2, ch[i - 1]) for i in range(depth - 1, 0, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)
        self.cls = ClsHead(ch[-1]) if aux_cls else None

    def forward(self, x):
        feats, h = [], x
        for i, e in enumerate(self.enc):
            h = e(h if i == 0 else F.max_pool2d(h, 2)); feats.append(h)
        bottleneck, h = feats[-1], feats[-1]
        for u, d, skip in zip(self.up, self.dec, reversed(feats[:-1])):
            h = d(torch.cat([u(h), skip], 1))
        return {'seg': self.out(h), 'cls': self.cls(bottleneck) if self.cls else None}


class UNetPP(nn.Module):
    """U-Net++ (Zhou et al.) : nœuds X(i,j) imbriqués ; sortie X(0, depth-1) ; option supervision profonde."""
    def __init__(self, base=32, depth=5, in_ch=3, aux_cls=False, deep_supervision=False):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.depth, self.deep_supervision = depth, deep_supervision
        self.enc = nn.ModuleList([double_conv(in_ch if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        self.up, self.nodes = nn.ModuleDict(), nn.ModuleDict()
        for j in range(1, depth):
            for i in range(depth - j):
                self.up[f'{i}_{j}'] = nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2)
                self.nodes[f'{i}_{j}'] = double_conv(ch[i] * (j + 1), ch[i])
        self.out = nn.Conv2d(ch[0], 1, 1)
        self.ds_out = nn.ModuleList([nn.Conv2d(ch[0], 1, 1) for _ in range(depth - 2)]) if deep_supervision else None
        self.cls = ClsHead(ch[-1]) if aux_cls else None

    def forward(self, x):
        X, h = {}, x
        for i, e in enumerate(self.enc):
            h = e(h if i == 0 else F.max_pool2d(h, 2)); X[(i, 0)] = h
        for j in range(1, self.depth):
            for i in range(self.depth - j):
                u = self.up[f'{i}_{j}'](X[(i + 1, j - 1)])
                X[(i, j)] = self.nodes[f'{i}_{j}'](torch.cat([X[(i, k)] for k in range(j)] + [u], 1))
        seg = self.out(X[(0, self.depth - 1)])
        out = {'seg': seg, 'cls': self.cls(X[(self.depth - 1, 0)]) if self.cls else None}
        if self.deep_supervision and self.training:
            out['ds'] = [o(X[(0, j)]) for j, o in enumerate(self.ds_out, start=1)]
        return out


class SmpWrapper(nn.Module):
    """U-Net / U-Net++ à encodeur ResNet (segmentation_models_pytorch) ; entrée [0,1] normalisée ImageNet."""
    def __init__(self, arch='unetpp', encoder='resnet34', pretrained=True, aux_cls=False):
        super().__init__()
        import segmentation_models_pytorch as smp
        cls = {'unet': smp.Unet, 'unetpp': smp.UnetPlusPlus}[arch]
        aux = {'classes': 1, 'dropout': 0.2} if aux_cls else None
        self.net = cls(encoder, encoder_weights='imagenet' if pretrained else None, classes=1, aux_params=aux)
        self.aux = aux_cls
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        out = self.net((x - self.mean) / self.std)
        if self.aux:
            seg, cls = out
            return {'seg': seg, 'cls': cls.squeeze(1)}
        return {'seg': out, 'cls': None}


def build_model(cfg: dict) -> nn.Module:
    arch = cfg['arch']
    aux = cfg.get('aux_cls', False)
    if arch == 'cnn':
        return SimpleCNN(base=cfg.get('base', 16), aux_cls=aux)
    if arch == 'unet':
        return UNet(base=cfg.get('base', 32), depth=cfg.get('depth', 5), aux_cls=aux)
    if arch == 'unetpp':
        return UNetPP(base=cfg.get('base', 32), depth=cfg.get('depth', 5), aux_cls=aux,
                      deep_supervision=cfg.get('deep_supervision', False))
    if arch.startswith('smp_'):
        return SmpWrapper(arch=arch[4:], encoder=cfg.get('encoder', 'resnet34'),
                          pretrained=cfg.get('pretrained', True), aux_cls=aux)
    raise ValueError(arch)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def matched_unet_base(unetpp_base, depth=5, tol_search=range(4, 129)):
    """Largeur de U-Net donnant le nombre de paramètres le plus proche d'un U-Net++ (comparaison à capacité égale)."""
    target = n_params(UNetPP(base=unetpp_base, depth=depth))
    return min(tol_search, key=lambda b: abs(n_params(UNet(base=b, depth=depth)) - target))
