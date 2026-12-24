"""Tests de la validation croisée par groupes (make_cv_splits.py, analyze_cv.py), sans BUSI.
Exécution : python tests/test_cv.py   (ou pytest)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analyze_cv as A        # noqa: E402
import make_cv_splits as S    # noqa: E402


def test_folds_are_valid_and_frozen():
    df = pd.read_csv(S.SRC, encoding='utf-8-sig')
    folds = S.make_folds(df)
    S.check_folds(folds)                                          # groupes intacts, chaque image testée une fois
    for i, f in enumerate(folds):
        assert f.id.tolist() == df.id.tolist()                    # même ordre que la partition figée (cache d'images)
        assert set(f.split) == {'train', 'val', 'test'}
        assert f[f.split == 'test'].classe.nunique() == 3
        saved = ROOT / 'splits' / 'cv5' / f'partition_fold{i}.csv'
        if saved.exists():                                        # les plis versionnés sont bien ceux du générateur
            assert pd.read_csv(saved).equals(f.reset_index(drop=True)), saved


def synthetic(rng):
    rows = []
    for name, shift, fa_p in [('ARA_full', 0.05, 0.1), ('U0_bce_dice', 0.0, 0.5)]:
        r2 = np.random.default_rng(0)                             # mêmes images, mêmes groupes pour les deux modèles
        for i in range(200):
            les = i < 150
            rows.append({'id': f'im{i}', 'group': f'g{i // 2}', 'fold': i % 5, 'name': name, 'seed': 42,
                         'has_lesion': les, 'Dice': float(np.clip(r2.uniform(0.4, 0.9) + shift, 0, 1)) if les else np.nan,
                         'false_alarm': (not les) and bool(rng.random() < fa_p), 'size_bin': 'small', 'detected': les})
    return pd.DataFrame(rows)


def test_pooled_paired_statistics():
    P = synthetic(np.random.default_rng(1))
    r = A.pooled(P, 'ARA_full', 'U0_bce_dice')
    assert r['n_lesion_images'] == 150 and r['n_normal'] == 50
    assert abs(r['diff'] - 0.05) < 0.01 and r['ci_lo'] > 0 and r['p_wilcoxon'] < 1e-3
    assert r['FA_A'] < r['FA_B'] and r['FA_only_B'] > r['FA_only_A'] and 0 <= r['p_mcnemar'] <= 1
    assert r['FA_A_lo'] <= r['FA_A'] / 50 <= r['FA_A_hi']
    F = A.per_fold(P)
    assert len(F) == 10 and F.n_normal.sum() == 100
    tex = A.latex(F, r, 'ARA_full', 'U0_bce_dice')
    assert '\\newcommand{\\tabCV}' in tex and '\\rCvDiff' in tex and 'ARA-U-Net++' in tex


def test_wilson():
    lo, hi = A.wilson(0, 20)
    assert lo == 0 or abs(lo) < 1e-12
    assert 0.1 < hi < 0.2
    lo, hi = A.wilson(10, 20)
    assert lo < 0.5 < hi


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('OK', name)
