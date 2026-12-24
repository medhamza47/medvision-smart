"""Agrège la validation croisée stratifiée par groupes (run.py --fold k) : U-Net++ de base contre ARA-U-Net++.

    python analyze_cv.py [--results results_cv] [--latex ../../docs/02_livrables/article] [--a ARA_full] [--b U0_bce_dice]

Point de fonctionnement « post » (seuil et aire minimale calibrés sur la validation DE CHAQUE PLI).
- Par pli : Dice (images avec lésion), Dice des petites lésions (terciles de surface définis sur le train du pli),
  sensibilité image, fausses alarmes sur les images normales du pli.
- Données regroupées (chaque image est testée une fois sur les 5 plis) : différence de Dice appariée par image,
  IC95 % par bootstrap des groupes de quasi-doublons, Wilcoxon ; fausses alarmes sur les 133 normales avec IC de
  Wilson et test de McNemar exact (paires discordantes).
Limite assumée : la résolution et les hyperparamètres d'ARA viennent de la sélection sur la validation du protocole
principal ; les plis estiment la variabilité due à la partition, pas une sélection imbriquée.
Sorties : results_cv/_analysis/cv_per_fold.csv, cv_pooled.csv ; docs/02_livrables/article/results_cv_en.tex (\\tabCV, macros \\rCv...).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
for stream in (sys.stdout, sys.stderr):      # consoles Windows (cp1252) : caractères comme « Δ »
    try:
        stream.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        pass
from mvr import data as D            # noqa: E402

GROUP, POINT, NBOOT = 'E5_ablation', 'post', 2000
PRETTY = {'U0_bce_dice': 'U-Net++ (BCE+Dice)', 'U1_bce_tversky_fixed': 'U-Net++ (BCE+Tversky fixed)', 'ARA_full': 'ARA-U-Net++'}


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(['true', '1', '1.0'])


def load(results: Path, names) -> pd.DataFrame:
    """Résultats par image du point 'post', toutes graines, avec pli, nom et tercile de taille (train du pli)."""
    rows = []
    for fold_dir in sorted(results.glob('fold*')):
        fold = int(fold_dir.name[4:])
        part = ICI / 'splits' / 'cv5' / f'partition_fold{fold}.csv'
        busi = D.load_busi(part)
        tr = busi.idx('train')
        cuts = np.quantile([busi.masks[i].mean() for i in tr if busi.masks[i].any()], [1 / 3, 2 / 3])
        rel = {busi.df.id[i]: busi.masks[i].mean() for i in range(len(busi.df))}
        for n in names:
            for f in sorted((fold_dir / GROUP / n).glob(f'seed*/test_per_image_{POINT}.csv')):
                d = pd.read_csv(f)
                d['fold'], d['name'], d['seed'] = fold, n, int(f.parent.name[4:])
                d['has_lesion'] = as_bool(d.has_lesion)
                d['false_alarm'] = as_bool(d.false_alarm) & ~d.has_lesion
                r = d.id.map(rel)
                d['size_bin'] = np.where(r <= cuts[0], 'small', np.where(r <= cuts[1], 'medium', 'large'))
                rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def per_fold(P: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (fold, name, seed), d in P.groupby(['fold', 'name', 'seed']):
        les, nor = d[d.has_lesion], d[~d.has_lesion]
        out.append({'fold': fold, 'name': name, 'seed': seed, 'Dice': les.Dice.mean(),
                    'Dice_small': les[les.size_bin == 'small'].Dice.mean(), 'Sensitivity_img': les.detected.astype(bool).mean(),
                    'FA_count': int(nor.false_alarm.sum()), 'n_normal': len(nor), 'n_lesion': len(les)})
    return pd.DataFrame(out)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def pooled(P: pd.DataFrame, a: str, b: str, rng=np.random.default_rng(42)) -> dict | None:
    """Comparaison appariée A-B sur toutes les images (chaque image testée une fois), graines communes moyennées."""
    pa, pb = P[P.name == a], P[P.name == b]
    seeds = sorted(set(pa.seed) & set(pb.seed))
    if not seeds:
        return None
    pa, pb = pa[pa.seed.isin(seeds)], pb[pb.seed.isin(seeds)]
    la = pa[pa.has_lesion].pivot_table(index='id', columns='seed', values='Dice').mean(1)
    lb = pb[pb.has_lesion].pivot_table(index='id', columns='seed', values='Dice').mean(1)
    common = la.index.intersection(lb.index)
    d = (la[common] - lb[common]).to_numpy()
    grp = pa.drop_duplicates('id').set_index('id').loc[common, 'group'].to_numpy()
    ug = np.unique(grp); members = [np.flatnonzero(grp == g) for g in ug]
    boots = [d[np.concatenate([members[k] for k in rng.integers(len(ug), size=len(ug))])].mean() for _ in range(NBOOT)]
    # fausses alarmes : majorité sur les graines communes (une graine en pratique)
    fa = lambda p: p[~p.has_lesion].groupby('id').false_alarm.mean() >= 0.5
    fa_a, fa_b = fa(pa), fa(pb)
    ids = fa_a.index.intersection(fa_b.index)
    fa_a, fa_b = fa_a[ids], fa_b[ids]
    only_a, only_b = int((fa_a & ~fa_b).sum()), int((~fa_a & fa_b).sum())
    n_norm = len(ids)
    res = {'A': a, 'B': b, 'n_seeds': len(seeds), 'n_lesion_images': len(d), 'n_groups': len(ug),
           'Dice_A': la[common].mean(), 'Dice_B': lb[common].mean(), 'diff': d.mean(),
           'ci_lo': np.percentile(boots, 2.5), 'ci_hi': np.percentile(boots, 97.5),
           'p_wilcoxon': wilcoxon(d)[1] if np.any(d != 0) else 1.0,
           'n_normal': n_norm, 'FA_A': int(fa_a.sum()), 'FA_B': int(fa_b.sum()),
           'FA_only_A': only_a, 'FA_only_B': only_b,
           'p_mcnemar': binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0}
    for k in ('A', 'B'):
        lo, hi = wilson(res[f'FA_{k}'], n_norm)
        res[f'FA_{k}_lo'], res[f'FA_{k}_hi'] = lo, hi
    return res


def latex(F: pd.DataFrame, pool: dict | None, a: str, b: str) -> str:
    L = ['% Généré par deep-learning/medvision_research/analyze_cv.py — ne pas modifier à la main.']
    mac = lambda k, v: L.append(f'\\newcommand{{\\{k}}}{{{v}}}')
    ms = lambda s, d=3: '--' if not len(s.dropna()) else f'{s.mean():.{d}f}' + (f'\\,$\\pm$\\,{s.std(ddof=1):.{d}f}' if len(s.dropna()) > 1 else '')
    rows = []
    for n in (b, a):
        f = F[F.name == n].groupby('fold')[['Dice', 'Dice_small', 'Sensitivity_img', 'FA_count', 'n_normal']].mean()
        if f.empty:
            continue
        rows.append([PRETTY.get(n, n), str(len(f)), ms(f.Dice), ms(f.Dice_small), ms(f.Sensitivity_img, 2),
                     f'{int(round(f.FA_count.sum()))}/{int(f.n_normal.sum())}'])
    L.append('\\newcommand{\\tabCV}{%')
    L.append('\\begin{tabular}{lccccc}\\toprule')
    L.append(r'Configuration & Folds & Dice & Dice (small) & Sens.\ (img) & FA (all normal) \\ \midrule')
    L += [' & '.join(r) + r' \\' for r in rows]
    L.append(r'\bottomrule\end{tabular}}')
    mac('rCvFolds', F.fold.nunique())
    if pool:
        mac('rCvDiff', f"{pool['diff']:+.3f}"); mac('rCvCI', f"[{pool['ci_lo']:+.3f}; {pool['ci_hi']:+.3f}]")
        mac('rCvP', '$<$0.001' if pool['p_wilcoxon'] < 1e-3 else f"{pool['p_wilcoxon']:.3f}")
        mac('rCvNormal', pool['n_normal'])
        for k, key in (('A', 'Ara'), ('B', 'Base')):
            mac(f'rCvFA{key}', pool[f'FA_{k}'])
            mac(f'rCvFA{key}CI', f"[{100 * pool[f'FA_{k}_lo']:.0f}; {100 * pool[f'FA_{k}_hi']:.0f}]\\%")
        mac('rCvMcNemar', '$<$0.001' if pool['p_mcnemar'] < 1e-3 else f"{pool['p_mcnemar']:.3f}")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=ICI / 'results_cv')
    ap.add_argument('--latex', type=Path, default=ICI.parents[1] / 'docs' / '02_livrables' / 'article')
    ap.add_argument('--a', default='ARA_full')
    ap.add_argument('--b', default='U0_bce_dice')
    a = ap.parse_args()
    P = load(a.results, [a.a, a.b])
    if P.empty:
        raise SystemExit(f'Aucun résultat dans {a.results}/fold*/{GROUP}/ : lancer run.py --fold k.')
    F = per_fold(P)
    pool = pooled(P, a.a, a.b)
    out = a.results / '_analysis'; out.mkdir(parents=True, exist_ok=True)
    F.to_csv(out / 'cv_per_fold.csv', index=False)
    if pool:
        pd.DataFrame([pool]).to_csv(out / 'cv_pooled.csv', index=False)
    a.latex.mkdir(parents=True, exist_ok=True)
    (a.latex / 'results_cv_en.tex').write_text(latex(F, pool, a.a, a.b), encoding='utf-8')
    print(F.groupby('name')[['Dice', 'Dice_small', 'Sensitivity_img', 'FA_count']].agg(['mean', 'std']).round(3).to_string())
    if pool:
        print(f"\nRegroupé ({pool['n_lesion_images']} images avec lésion, {pool['n_groups']} groupes) : "
              f"ΔDice {a.a} - {a.b} = {pool['diff']:+.3f} IC95 [{pool['ci_lo']:+.3f}; {pool['ci_hi']:+.3f}], "
              f"Wilcoxon p = {pool['p_wilcoxon']:.3g}")
        print(f"Fausses alarmes sur {pool['n_normal']} normales : {a.a} {pool['FA_A']}, {a.b} {pool['FA_B']} "
              f"(discordantes {pool['FA_only_A']}/{pool['FA_only_B']}, McNemar p = {pool['p_mcnemar']:.3g})")
    print('OK :', out, '|', a.latex / 'results_cv_en.tex')


if __name__ == '__main__':
    main()
