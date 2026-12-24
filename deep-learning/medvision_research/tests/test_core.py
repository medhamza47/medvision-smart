"""Tests unitaires du paquet mvr. Exécution : python tests/test_core.py   (ou pytest)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvr import data as D, losses as Lo, metrics as M, models as Mo   # noqa: E402
from mvr.augment import augment                                       # noqa: E402


def test_letterbox_roundtrip():
    rng = np.random.default_rng(0)
    for h, w in [(471, 562), (600, 400), (500, 500)]:
        m = np.zeros((h, w), bool); m[100:300, 150:350] = True
        for s in (96, 256, 512):
            lb = D.letterbox_params(h, w, s)
            assert max(lb.nh, lb.nw) == s and lb.nh <= s and lb.nw <= s
            small = D.letterbox_mask(m, lb)
            assert not small[~D.valid_region(lb)].any()                     # rien dans le padding
            back = D.to_original(small.astype(np.float32), lb) >= 0.5
            assert back.shape == (h, w)
            inter = (back & m).sum(); dice = 2 * inter / (back.sum() + m.sum())
            assert dice > (0.95 if s >= 256 else 0.9), (h, w, s, dice)
        img = rng.integers(0, 255, (h, w), dtype=np.uint8)
        assert D.letterbox_image(img, D.letterbox_params(h, w, 128)).shape == (128, 128)


def test_metrics_known_shapes():
    gt = np.zeros((100, 100), bool); gt[20:40, 20:40] = True
    r = M.image_metrics(gt.copy(), gt)
    assert r['Dice'] == 1 and r['HD95'] == 0 and r['ASSD'] == 0 and r['category'] == 'correct'
    shifted = np.roll(gt, 5, axis=1)
    r = M.image_metrics(shifted, gt)
    assert 4.9 <= r['HD95'] <= 5.1 and 0 < r['ASSD'] <= 5
    r = M.image_metrics(np.zeros_like(gt), gt)                              # prédiction vide sur lésion
    assert r['Dice'] == 0 and r['HD95'] == np.hypot(100, 100) and r['missed'] and r['category'] == 'missed'
    normal = np.zeros_like(gt)
    r = M.image_metrics(gt, normal)                                         # fausse alarme
    assert r['false_alarm'] and 'Dice' not in r and abs(r['false_area_pct'] - 4.0) < 1e-9
    assert M.remove_small(gt, 401).sum() == 0 and M.remove_small(gt, 400).sum() == 400


def test_losses():
    torch.manual_seed(0)
    y = torch.zeros(4, 1, 32, 32); y[0, :, 5:15, 5:15] = 1; y[1, :, 10:12, 10:12] = 1   # 2 positives, 2 normales
    v = torch.ones_like(y)
    z = torch.randn(4, 1, 32, 32, requires_grad=True)
    for name, extra in [('bce', {}), ('dice', {}), ('bce_dice', {}), ('focal', {}), ('tversky', {}),
                        ('focal_tversky', {}), ('ara', dict(adaptive=True, tau=0.05, hn_lambda=1.0, hn_k=0.05))]:
        loss, terms = Lo.Criterion(dict(loss=name, **extra))({'seg': z, 'cls': None}, y, v)
        assert torch.isfinite(loss) and loss.item() >= 0, name
        loss.backward(retain_graph=True)
    a, b, r = Lo.adaptive_betas(y, v, 0.05)
    assert b[1] > b[0] > 0.5 and torch.allclose(a + b, torch.ones_like(a))     # petite lésion -> beta plus grand
    hn = Lo.hard_negative_loss(z, v, torch.tensor([False, False, False, False]), 0.05)
    assert hn.item() == 0                                                       # pas d'image normale -> 0
    big = torch.full((1, 1, 8, 8), 5.0)
    assert Lo.hard_negative_loss(big, torch.ones_like(big), torch.tensor([True]), 0.1).item() > 4.9
    # ARA avec branche de classification
    out = {'seg': z, 'cls': torch.zeros(4, requires_grad=True)}
    loss, terms = Lo.Criterion(dict(loss='ara', adaptive=True, hn_lambda=1, cls_mu=0.5))(out, y, v)
    assert set(terms) == {'bce', 'tversky', 'hn', 'cls'}


def test_models_and_augment():
    x = torch.rand(2, 3, 64, 64)
    for cfg in [dict(arch='unet', base=8), dict(arch='unetpp', base=8, aux_cls=True), dict(arch='cnn', base=8)]:
        out = Mo.build_model(cfg)(x)
        assert out['seg'].shape == (2, 1, 64, 64)
        assert (out['cls'] is not None) == cfg.get('aux_cls', False)
    b = Mo.matched_unet_base(32)
    pp, u = Mo.n_params(Mo.UNetPP(base=32)), Mo.n_params(Mo.UNet(base=b))
    assert abs(u - pp) / pp < 0.05, (b, u, pp)
    xi = torch.rand(2, 1, 64, 64); yi = (torch.rand(2, 1, 64, 64) > 0.8).float(); vi = torch.ones_like(yi)
    xa, ya, va = augment(xi, yi, vi)
    assert xa.shape == xi.shape and set(ya.unique().tolist()) <= {0.0, 1.0} and float(xa.max()) <= 1


def test_ap():
    gt = np.zeros((50, 50), bool); gt[10:20, 10:20] = True
    ap = M.average_precision([[(gt.copy(), 0.9)]], [[gt]])
    assert ap['AP50'] == 1.0


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('OK', name)
