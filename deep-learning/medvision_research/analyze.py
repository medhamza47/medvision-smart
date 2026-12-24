"""Agrège la campagne : tableaux CSV, figures (anglais) et macros/tableaux LaTeX de l'article.

    python analyze.py [--results results] [--latex ../../docs/02_livrables/article]
Toutes les sélections reposent sur la VALIDATION ; le test ne sert qu'aux chiffres rapportés.
Les groupes absents sont simplement ignorés (le script peut tourner en cours de campagne).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
from mvr import data as D            # noqa: E402
from mvr import train as T           # noqa: E402
from mvr import metrics as M         # noqa: E402

warnings.filterwarnings('ignore')
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ('#257de0', '#f47230', '#00b894', '#f2a600',
                                                           '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
COL1, COL2 = 3.45, 7.1
NBOOT, RNG = 2000, np.random.default_rng(42)
PRETTY = {'U0_bce_dice': 'U-Net++ (BCE+Dice)', 'U1_bce_tversky_fixed': 'U-Net++ (BCE+Tversky fixed)',
          'VA_adaptive': 'A: adaptive Tversky', 'VB_hard_negative': 'B: hard-negative mining',
          'VC_classification': 'C: auxiliary classification', 'VD_adaptive_hn': 'D: adaptive + HN',
          'ARA_full': 'ARA-U-Net++', 'otsu': 'Otsu', 'random_forest': 'Random Forest',
          'yolo11n_seg_coco': 'YOLO11n-seg (COCO)', 'yolo11n_seg_scratch': 'YOLO11n-seg (scratch)',
          'unetpp_b32': 'U-Net++ (32)', 'unet_b32': 'U-Net (32)', 'cnn_b32': 'Simple CNN (32)',
          'smp_unet_r34_imagenet': 'U-Net, ResNet34 (ImageNet)', 'smp_unetpp_r34_imagenet': 'U-Net++, ResNet34 (ImageNet)',
          'smp_unetpp_r34_imagenet_ARA': 'ARA-U-Net++, ResNet34 (ImageNet)'}


def pretty(n):
    if n.startswith('unet_b') and n.endswith('_matched'):
        return f'U-Net ({n.split("_")[1][1:]}, param.-matched)'
    return PRETTY.get(n, n)


# ------------------------------------------------------------------ chargement
def load(results: Path):
    rows, per = [], []
    for f in sorted(results.glob('*/*/seed*/meta.json')):
        m = json.loads(f.read_text(encoding='utf-8'))
        if 'summary' not in m:
            continue
        g, n, s = f.parts[-4], f.parts[-3], int(f.parts[-2][4:])
        for point, summ in m['summary'].items():
            rows.append({'group': g, 'name': n, 'seed': s, 'point': point, **summ, 'params_M': (m.get('params') or 0) / 1e6,
                         'train_time_s': m.get('train_time_s'), 'epochs_run': m.get('epochs_run'),
                         'latency_median_ms': (m.get('latency') or {}).get('median_ms'),
                         'latency_p95_ms': (m.get('latency') or {}).get('p95_ms'), 'size': m['config'].get('size'),
                         'val_score': (m.get('val_summary') or {}).get('Dice_all_empty1')})
            pi = f.parent / f'test_per_image_{point}.csv'
            if pi.exists():
                d = pd.read_csv(pi); d['group'], d['name'], d['seed'], d['point'] = g, n, s, point
                per.append(d)
    return pd.DataFrame(rows), (pd.concat(per, ignore_index=True) if per else pd.DataFrame())


def ms(series, d=3):
    s = series.dropna()
    if not len(s):
        return '--'
    return f'{s.mean():.{d}f}' + (f'\\,$\\pm$\\,{s.std(ddof=1):.{d}f}' if len(s) > 1 else '')


def size_bins(busi):
    """Seuils de taille définis sur l'ENTRAÎNEMENT : terciles de la surface relative des lésions."""
    tr = busi.idx('train')
    r = np.array([busi.masks[i].mean() for i in tr if busi.masks[i].any()])
    return np.quantile(r, [1 / 3, 2 / 3])


def add_size(per, busi, cuts):
    rel = {busi.df.id[i]: busi.masks[i].mean() for i in range(len(busi.df))}
    per = per.copy()
    per['rel_area'] = per.id.map(rel)
    per['size_bin'] = np.where(per.rel_area <= cuts[0], 'small', np.where(per.rel_area <= cuts[1], 'medium', 'large'))
    per.loc[~per.has_lesion, 'size_bin'] = 'normal'
    return per


def paired(per, a, b, group, point='post'):
    """Différence de Dice A-B par image (images avec lésion), moyennée sur les graines communes ;
    IC95 % par bootstrap apparié des groupes de quasi-doublons ; Wilcoxon ; variabilité entre graines."""
    pa = per[(per.group == group) & (per.name == a) & (per.point == point) & per.has_lesion]
    pb = per[(per.group == group) & (per.name == b) & (per.point == point) & per.has_lesion]
    seeds = sorted(set(pa.seed) & set(pb.seed))
    if not seeds:
        return None
    da = pa[pa.seed.isin(seeds)].pivot_table(index='id', columns='seed', values='Dice')
    db = pb[pb.seed.isin(seeds)].pivot_table(index='id', columns='seed', values='Dice')
    diff = (da - db).mean(1)
    groups = pa.drop_duplicates('id').set_index('id').loc[diff.index, 'group'].to_numpy()
    ug = np.unique(groups); members = [np.flatnonzero(groups == g) for g in ug]
    d = diff.to_numpy()
    boots = [d[np.concatenate([members[k] for k in RNG.integers(len(ug), size=len(ug))])].mean() for _ in range(NBOOT)]
    seed_diff = (da - db).mean(0)
    return {'A': a, 'B': b, 'n_seeds': len(seeds), 'n_images': len(d), 'diff': d.mean(),
            'ci_lo': np.percentile(boots, 2.5), 'ci_hi': np.percentile(boots, 97.5),
            'p_wilcoxon': wilcoxon(d)[1] if np.any(d != 0) else 1.0,
            'seed_diff_mean': seed_diff.mean(), 'seed_diff_sd': seed_diff.std(ddof=1) if len(seeds) > 1 else np.nan}


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf'); fig.savefig(out / f'{name}.png', dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(ICI / 'results'))
    ap.add_argument('--latex', default=str(ICI.parents[1] / 'docs' / '02_livrables' / 'article'))
    a = ap.parse_args()
    results, latex = Path(a.results), Path(a.latex)
    out = results / '_analysis'; out.mkdir(parents=True, exist_ok=True)
    fig_dir = latex / 'figures'; fig_dir.mkdir(parents=True, exist_ok=True)
    R, PER = load(results)
    if R.empty:
        raise SystemExit('Aucun run terminé.')
    busi = D.load_busi()
    cuts = size_bins(busi)
    PER = add_size(PER, busi, cuts)
    R.to_csv(out / 'all_runs.csv', index=False); PER.to_csv(out / 'all_test_per_image.csv', index=False)
    agg_cols = ['Dice', 'IoU', 'Precision', 'Recall', 'HD95', 'ASSD', 'Sensitivity_img', 'Specificity_img', 'FA_count',
                'n_normal', 'false_area_normal_pct', 'localized_rate', 'missed_count', 'Dice_all_empty1', 'AP50', 'AP50_95',
                'params_M', 'train_time_s', 'latency_median_ms', 'latency_p95_ms', 'epochs_run', 'val_score']
    agg_cols = [c for c in agg_cols if c in R.columns]
    AG = R.groupby(['group', 'name', 'point'])[agg_cols].agg(['mean', 'std', 'count'])
    AG.to_csv(out / 'summary_mean_sd.csv')
    L = ['% Généré par deep-learning/medvision_research/analyze.py — ne pas modifier à la main.']
    mac = lambda k, v: L.append(f'\\newcommand{{\\{k}}}{{{v}}}')

    def tab(name, header, rows, align):
        L.append(f'\\newcommand{{\\{name}}}{{%'); L.append(f'\\begin{{tabular}}{{{align}}}\\toprule')
        L.append(' & '.join(header) + r' \\ \midrule')
        L.extend(' & '.join(r) + r' \\' for r in rows); L.append(r'\bottomrule\end{tabular}}')

    def sel(group, name, point='post'):
        return R[(R.group == group) & (R.name == name) & (R.point == point)]

    def small_dice(group, name, point='post'):
        p = PER[(PER.group == group) & (PER.name == name) & (PER.point == point) & (PER.size_bin == 'small')]
        return p.groupby('seed').Dice.mean()

    def row(group, name, point='post'):
        s = sel(group, name, point)
        return [pretty(name), str(s.seed.nunique()), ms(s.Dice), ms(small_dice(group, name, point)), ms(s.HD95, 1),
                ms(s.Sensitivity_img, 2), f"{ms(s.FA_count, 1)}/{int(s.n_normal.iloc[0]) if len(s) else 0}",
                ms(s.false_area_normal_pct, 2)]
    HDR = ['Configuration', 'Seeds', 'Dice', 'Dice (small)', 'HD95 (px)', 'Sens.\\ (img)', 'FA (normal)', 'FP area (\\%)']

    # ---- tailles de lésions (définies sur train)
    mac('rSmallCut', f'{100 * cuts[0]:.2f}'); mac('rLargeCut', f'{100 * cuts[1]:.2f}')
    te = busi.idx('test')
    rel_te = np.array([busi.masks[i].mean() for i in te if busi.masks[i].any()])
    for k, (lo, hi) in {'Small': (0, cuts[0]), 'Medium': (cuts[0], cuts[1]), 'Large': (cuts[1], 1)}.items():
        mac(f'rN{k}', int(((rel_te > lo) & (rel_te <= hi)).sum()))
    mac('rNtest', len(te)); mac('rNtestNormal', int(sum(not busi.masks[i].any() for i in te)))
    mac('rNtrain', len(busi.idx('train'))); mac('rNval', len(busi.idx('val')))
    van = results / 'E0_data' / 'vanishing_lesions.csv'
    if van.exists():
        v = pd.read_csv(van)
        tab('tabVanish', ['Size', 'Lesions vanished', 'Components lost', 'Median area error (\\%)', 'P95 area error (\\%)'],
            [[f"{int(r['size'])}", str(int(r.lesion_images_vanished)), f"{int(r.components_lost)}/{int(r.components_total)}",
              f'{r.median_area_error_pct:.2f}', f'{r.p95_area_error_pct:.2f}'] for _, r in v.iterrows()], 'lcccc')

    # ---- E1 résolution
    if (R.group == 'E1_resolution').any():
        names = sorted(R[R.group == 'E1_resolution'].name.unique(), key=lambda n: int(n.split('_')[-1]))
        tab('tabResolution', ['Input size', 'Seeds', 'Val.\\ score', 'Dice', 'Dice (small)', 'HD95 (px)', 'FA', 'Latency p50 (ms)', 'Train (min)'],
            [[n.split('_')[-1], str(sel('E1_resolution', n).seed.nunique()), ms(sel('E1_resolution', n).val_score),
              ms(sel('E1_resolution', n).Dice), ms(small_dice('E1_resolution', n)), ms(sel('E1_resolution', n).HD95, 1),
              ms(sel('E1_resolution', n).FA_count, 1), ms(sel('E1_resolution', n).latency_median_ms, 1),
              ms(sel('E1_resolution', n).train_time_s / 60, 1)] for n in names], 'lcccccccc')
        fig, axs = plt.subplots(1, 3, figsize=(COL2, 1.9))
        xs = [int(n.split('_')[-1]) for n in names]
        for ax, (col, lab) in zip(axs, [('Dice', 'Test Dice (lesion images)'), ('HD95', 'HD95 (original px)'),
                                         ('latency_median_ms', 'Latency p50 (ms)')]):
            m = [sel('E1_resolution', n)[col].mean() for n in names]
            sd = [sel('E1_resolution', n)[col].std(ddof=1) for n in names]
            ax.errorbar(xs, m, yerr=np.nan_to_num(sd), marker='o', ms=4, lw=1.5, color=BLUE, capsize=2)
            if col == 'Dice':
                ax.plot(xs, [small_dice('E1_resolution', n).mean() for n in names], marker='s', ms=4, lw=1.5, color=ORANGE, label='small lesions')
                ax.legend(frameon=False)
            ax.set_xscale('log', base=2); ax.set_xticks(xs); ax.set_xticklabels(xs); ax.set_title(lab); ax.set_xlabel('Input size (px)')
        save(fig, fig_dir, 'fig_resolution')

    # ---- E2 capacité / E2b optimisé / E3 pertes / E6 pré-entraînement / E0 références
    for grp, tname in [('E2_capacity', 'tabCapacity'), ('E3_losses', 'tabLosses'), ('E6_pretrained', 'tabPretrained'),
                       ('E0_references', 'tabReferences')]:
        if (R.group == grp).any():
            tab(tname, HDR, [row(grp, n) for n in R[R.group == grp].name.unique()], 'lccccccc')
    if (R.group == 'E2b_optimized').any():
        sub = R[(R.group == 'E2b_optimized') & (R.point == 'post')]
        best = {arch: sub[sub.name.str.startswith(arch + '_b')].groupby('name').val_score.mean().idxmax()
                for arch in ('unet', 'unetpp') if sub.name.str.startswith(arch + '_b').any()}
        tab('tabOptimized', HDR, [row('E2b_optimized', n) for n in best.values()], 'lccccccc')
        for arch, n in best.items():
            mac(f'rBest{"Unetpp" if arch == "unetpp" else "Unet"}', n.replace('_', '\\_'))
    if (R.group == 'E3_losses').any():
        sub = R[(R.group == 'E3_losses') & (R.point == 'thr')].groupby('name')[['Precision', 'Recall', 'FA_count']].mean()
        fig, ax = plt.subplots(figsize=(COL1, 2.4))
        ax.scatter(sub.Recall, sub.Precision, s=22, color=BLUE, zorder=3)
        for n, r in sub.iterrows():
            ax.annotate(n.replace('_', ' '), (r.Recall, r.Precision), fontsize=6.5, xytext=(3, 3), textcoords='offset points')
        ax.set_xlabel('Pixel recall (lesion images)'); ax.set_ylabel('Pixel precision'); ax.set_title('Loss functions: FP/FN trade-off (val.-calibrated threshold)')
        save(fig, fig_dir, 'fig_losses_tradeoff')

    # ---- E4 réglage ARA (validation uniquement)
    if (R.group == 'E4_ara_tuning').any():
        sub = R[(R.group == 'E4_ara_tuning') & (R.point == 'post')].groupby('name').val_score.mean().sort_index()
        tab('tabTuning', ['Variant (validation only)', 'Val.\\ Dice (all images, empty=1)'],
            [[n.replace('_', ' '), f'{v:.3f}'] for n, v in sub.items()], 'lc')

    # ---- E5 ablation : contribution principale
    if (R.group == 'E5_ablation').any():
        names = [n for n in PRETTY if n in set(R[R.group == 'E5_ablation'].name)]
        rows = [row('E5_ablation', n, 'raw') for n in names[:1]]
        rows[0][0] += ' (raw)'
        rows += [row('E5_ablation', n, 'post') for n in names]
        if (sel('E5_ablation', 'ARA_full', 'gate')).shape[0]:
            r_ = row('E5_ablation', 'ARA_full', 'gate'); r_[0] += ' + gate'; rows.append(r_)
        tab('tabAblation', HDR, rows, 'lccccccc')
        PT = [p for p in (paired(PER, x, y, 'E5_ablation') for x, y in
                          [('ARA_full', 'U0_bce_dice'), ('ARA_full', 'U1_bce_tversky_fixed'), ('VA_adaptive', 'U1_bce_tversky_fixed'),
                           ('VB_hard_negative', 'U1_bce_tversky_fixed'), ('VC_classification', 'U1_bce_tversky_fixed')]) if p]
        if PT:
            pd.DataFrame(PT).to_csv(out / 'paired_ablation.csv', index=False)
            tab('tabPaired', ['Comparison (A $-$ B, post-processed)', 'Seeds', '$\\Delta$Dice', '95\\% CI', '$p$', 'Seed $\\Delta$ (s.d.)'],
                [[f"{pretty(p['A'])} $-$ {pretty(p['B'])}", str(p['n_seeds']), f"{p['diff']:+.3f}",
                  f"[{p['ci_lo']:+.3f}; {p['ci_hi']:+.3f}]", '$<$0.001' if p['p_wilcoxon'] < 1e-3 else f"{p['p_wilcoxon']:.3f}",
                  f"{p['seed_diff_mean']:+.3f} ({p['seed_diff_sd']:.3f})" if p['n_seeds'] > 1 else '--'] for p in PT], 'lccccc')
        for n, key in [('U0_bce_dice', 'Base'), ('ARA_full', 'Ara'), ('U1_bce_tversky_fixed', 'Tv')]:
            for point in ('raw', 'post'):
                s = sel('E5_ablation', n, point)
                if len(s):
                    P_ = point.capitalize()
                    mac(f'r{key}Dice{P_}', ms(s.Dice)); mac(f'r{key}FA{P_}', ms(s.FA_count, 1))
                    mac(f'r{key}Sens{P_}', ms(s.Sensitivity_img, 2)); mac(f'r{key}Small{P_}', ms(small_dice('E5_ablation', n, point)))
                    mac(f'r{key}HD{P_}', ms(s.HD95, 1))
        # courbes sensibilité / fausses alarmes (test) et comparaison à sensibilité comparable (seuil choisi sur val)
        fig, ax = plt.subplots(figsize=(COL1, 2.4))
        comp = []
        for n, col in [('U0_bce_dice', BLUE), ('U1_bce_tversky_fixed', AQUA), ('ARA_full', ORANGE)]:
            curves = [pd.read_csv(f) for f in (results / 'E5_ablation' / n).glob('seed*/sens_fa_curve.csv')]
            if not curves:
                continue
            c = pd.concat(curves).groupby(['split', 'threshold'])[['sensitivity', 'fa_rate', 'dice']].mean().reset_index()
            t_ = c[c.split == 'test']
            ax.plot(100 * t_.fa_rate, 100 * t_.sensitivity, marker='o', ms=2.5, lw=1.3, color=col, label=pretty(n))
            v_ = c[c.split == 'val']
            comp.append((n, v_, t_))
        ax.set_xlabel('False alarms on normal test images (%)'); ax.set_ylabel('Image-level sensitivity (%)')
        ax.set_title('Sensitivity vs false alarms (threshold sweep)'); ax.legend(frameon=False, loc='lower right')
        save(fig, fig_dir, 'fig_sens_fa')
        if comp:
            target = min(v_.sensitivity.max() for _, v_, _ in comp) - 1e-9
            target = min(target, 0.95)
            rows = []
            for n, v_, t_ in comp:
                ok = v_[v_.sensitivity >= target]
                thr = ok.threshold.max()              # seuil le plus haut atteignant la sensibilité cible sur VALIDATION
                tt = t_[np.isclose(t_.threshold, thr)].iloc[0]
                rows.append([pretty(n), f'{thr:.2f}', f'{100 * tt.sensitivity:.1f}', f'{100 * tt.fa_rate:.1f}', f'{tt.dice:.3f}'])
            mac('rTargetSens', f'{100 * target:.0f}')
            tab('tabIsoSens', ['Configuration', 'Threshold (val.)', 'Sens.\\ test (\\%)', 'FA test (\\%)', 'Dice'], rows, 'lcccc')
        # catégories d'erreurs
        cats = ['correct', 'under-segmentation', 'over-segmentation', 'misplaced/irregular', 'missed']
        fig, ax = plt.subplots(figsize=(COL1, 1.9))
        show = [n for n in ('U0_bce_dice', 'ARA_full') if n in names]
        for k, n in enumerate(show):
            p = PER[(PER.group == 'E5_ablation') & (PER.name == n) & (PER.point == 'post') & PER.has_lesion]
            cnt = p.groupby('seed').category.value_counts().unstack(fill_value=0).reindex(columns=cats, fill_value=0).mean()
            ax.barh(np.arange(len(cats)) + (k - 0.5) * 0.38, cnt.to_numpy(), 0.36, color=[BLUE, ORANGE][k], label=pretty(n))
        ax.set_yticks(range(len(cats))); ax.set_yticklabels(cats); ax.invert_yaxis(); ax.set_xlabel('Lesion test images (mean over seeds)')
        ax.legend(frameon=False, loc='lower right'); save(fig, fig_dir, 'fig_error_categories')
        # Dice par taille et par classe (effectifs)
        fig, axs = plt.subplots(1, 2, figsize=(COL2, 1.9))
        for k, n in enumerate(show):
            p = PER[(PER.group == 'E5_ablation') & (PER.name == n) & (PER.point == 'post') & PER.has_lesion]
            bs = p.groupby(['seed', 'size_bin']).Dice.mean().unstack().reindex(columns=['small', 'medium', 'large'])
            axs[0].errorbar(np.arange(3) + (k - 0.5) * 0.1, bs.mean(), yerr=np.nan_to_num(bs.std(ddof=1)), marker='o', ms=4,
                            lw=1.4, capsize=2, color=[BLUE, ORANGE][k], label=pretty(n))
            cl = p.groupby(['seed', 'classe']).Dice.mean().unstack()
            axs[1].bar(np.arange(cl.shape[1]) + (k - 0.5) * 0.38, cl.mean(), 0.36, color=[BLUE, ORANGE][k], label=pretty(n))
            axs[1].set_xticks(range(cl.shape[1]))
            nb = p[p.seed == p.seed.min()].classe.value_counts()
            axs[1].set_xticklabels([f'{c} (n={nb.get(c, 0)})' for c in cl.columns])
        ns = p[p.seed == p.seed.min()].size_bin.value_counts()
        axs[0].set_xticks(range(3)); axs[0].set_xticklabels([f'{b} (n={ns.get(b, 0)})' for b in ['small', 'medium', 'large']])
        axs[0].set_ylabel('Mean Dice'); axs[0].set_ylim(0, 1); axs[0].set_title('By lesion size (train-defined terciles)')
        axs[1].set_ylim(0, 1); axs[1].set_title('By lesion class'); axs[0].legend(frameon=False, loc='lower right')
        save(fig, fig_dir, 'fig_size_class')
        # courbes d'apprentissage (graine la plus petite)
        fig, axs = plt.subplots(1, 2, figsize=(COL2, 1.9))
        for n, col in [('U0_bce_dice', BLUE), ('ARA_full', ORANGE)]:
            hs = sorted((results / 'E5_ablation' / n).glob('seed*/history.csv'))
            if not hs:
                continue
            h = pd.read_csv(hs[0])
            axs[0].plot(h.epoch, h.train_loss, color=col, lw=1.3, label=f'{pretty(n)} train')
            axs[0].plot(h.epoch, h.val_loss, color=col, lw=1.3, ls='--', label=f'{pretty(n)} val.')
            axs[1].plot(h.epoch, h.train_dice, color=col, lw=1.3, label=f'{pretty(n)} train')
            axs[1].plot(h.epoch, h.val_dice, color=col, lw=1.3, ls='--', label=f'{pretty(n)} val.')
        axs[0].set_xlabel('Epoch'); axs[0].set_ylabel('Loss'); axs[1].set_xlabel('Epoch'); axs[1].set_ylabel('Dice')
        axs[1].set_ylim(0, 1); axs[0].legend(frameon=False, fontsize=6); save(fig, fig_dir, 'fig_curves')
        gallery(results, busi, PER, fig_dir)
    (latex / 'results_en.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
    rapport = ICI.parents[1] / 'docs' / '02_livrables' / 'rapport'
    if rapport.exists() and latex.resolve() == (ICI.parents[1] / 'docs' / '02_livrables' / 'article').resolve():
        import shutil   # le rapport (français) réutilise les mêmes tableaux et figures
        (rapport / 'results_en.tex').write_text((latex / 'results_en.tex').read_text(encoding='utf-8'), encoding='utf-8')
        (rapport / 'figures').mkdir(exist_ok=True)
        for f in fig_dir.glob('fig_*.pdf'):
            shutil.copy2(f, rapport / 'figures' / f.name)
    print('OK :', out, '|', latex / 'results_en.tex')


def gallery(results, busi, PER, fig_dir):
    """Exemples : correcte, sous-segmentation, sur-segmentation, lésion manquée, fausse alarme (ARA, 1re graine)."""
    n = 'ARA_full' if (results / 'E5_ablation' / 'ARA_full').exists() else 'U0_bce_dice'
    runs = sorted((results / 'E5_ablation' / n).glob('seed*'))
    if not runs:
        return
    run = runs[0]; seed = int(run.name[4:])
    meta = json.loads((run / 'meta.json').read_text(encoding='utf-8'))
    size = meta['config']['size']; cal = meta['calibration']
    z = np.load(run / 'predictions.npz')
    p = PER[(PER.group == 'E5_ablation') & (PER.name == n) & (PER.seed == seed) & (PER.point == 'post')].reset_index(drop=True)
    picks = []
    for cat in ['correct', 'under-segmentation', 'over-segmentation', 'missed']:
        c = p[p.category == cat]
        if len(c):
            picks.append((cat, c.sort_values('Dice').index[len(c) // 2]))
    fa = p[(~p.has_lesion) & (p.false_alarm == True)]          # noqa: E712
    if len(fa):
        picks.append(('false alarm (normal)', fa.index[0]))
    if not picks:
        return
    fig, axs = plt.subplots(1, len(picks), figsize=(COL2, 1.75))
    for ax, (cat, k) in zip(np.atleast_1d(axs), picks):
        i = int(z['test_idx'][k])
        lb = D.letterbox_params(*busi.images[i].shape, size)
        prob = D.to_original(z['test_prob'][k].astype(np.float32) / 255, lb)
        pred = M.remove_small(prob >= cal['post_thr'], int(cal['post_min_area_frac'] * prob.size))
        ax.imshow(busi.images[i], cmap='gray')
        if busi.masks[i].any():
            ax.contour(busi.masks[i], [.5], colors=[AQUA], linewidths=0.9)
        if pred.any():
            ax.contour(pred, [.5], colors=[ORANGE], linewidths=0.9)
        title = cat + (f'\nDice {p.Dice[k]:.2f}' if p.has_lesion[k] else '')
        ax.set_title(title, fontsize=6.5); ax.axis('off')
    save(fig, fig_dir, 'fig_gallery')


if __name__ == '__main__':
    main()
