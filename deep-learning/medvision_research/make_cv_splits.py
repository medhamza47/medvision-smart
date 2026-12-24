"""Partitions de validation croisée stratifiée par groupes (fiche §4.2) : splits/cv5/partition_fold<k>.csv.

    python make_cv_splits.py            # 5 plis, graine 42 ; à exécuter une fois, puis versionner splits/cv5/

Pour chaque pli k : test = pli k (≈ 20 %) ; validation ≈ 1/8 du reste, tirée par groupes et stratifiée ; train = le reste.
Les groupes de quasi-doublons (colonne 'group' de la partition figée) ne sont jamais coupés et chaque image est testée
exactement une fois sur les 5 plis. Les lignes gardent l'ordre de partition_strict_v1.csv (même cache d'images).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ICI = Path(__file__).resolve().parent
SRC = ICI / 'splits' / 'partition_strict_v1.csv'


def make_folds(df: pd.DataFrame, k: int = 5, seed: int = 42, val_parts: int = 8) -> list[pd.DataFrame]:
    y, g = df.classe.to_numpy(), df.group.to_numpy()
    outer = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []
    for fold, (rest, test) in enumerate(outer.split(np.zeros(len(df)), y, g)):
        inner = StratifiedGroupKFold(n_splits=val_parts, shuffle=True, random_state=seed + fold)
        _, val_rel = next(inner.split(np.zeros(len(rest)), y[rest], g[rest]))
        split = np.full(len(df), 'train', dtype=object)
        split[test] = 'test'
        split[rest[val_rel]] = 'val'
        out = df[['id', 'classe', 'group']].copy()
        out['split'] = split
        folds.append(out)
    return folds


def check_folds(folds: list[pd.DataFrame]) -> None:
    tested = np.zeros(len(folds[0]), int)
    for f in folds:
        assert f.groupby('group').split.nunique().max() == 1, 'un groupe de quasi-doublons est coupé'
        tested += (f.split == 'test').to_numpy()
    assert (tested == 1).all(), 'chaque image doit être testée exactement une fois'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=Path, default=ICI / 'splits' / 'cv5')
    a = ap.parse_args()
    df = pd.read_csv(SRC, encoding='utf-8-sig')
    folds = make_folds(df, a.k, a.seed)
    check_folds(folds)
    a.out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(folds):
        f.to_csv(a.out / f'partition_fold{i}.csv', index=False, encoding='utf-8')
        c = pd.crosstab(f.split, f.classe)
        print(f'pli {i} : ' + ' | '.join(f'{s} {int(c.loc[s].sum())} ({", ".join(f"{k} {v}" for k, v in c.loc[s].items())})'
                                         for s in ('train', 'val', 'test')))
    print('OK :', a.out)


if __name__ == '__main__':
    main()
