"""Analyse des expériences de l'article : statistiques, figures EN ANGLAIS et tableaux LaTeX.

    python analyse.py
Entrées : runs/*.npz|json (run.py), le run notebook strict (référence) et l'ancien run (empreinte 16x16).
Sorties : resultats_article/*.csv, ../../docs/02_livrables/article/figures/*.pdf, ../../docs/02_livrables/article/results_en.tex
Relançable à tout moment : les familles sans run sont ignorées.
"""
import json
import pickle
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import mvlib as L

warnings.filterwarnings('ignore')
ICI = Path(__file__).resolve().parent
OUT = ICI / 'resultats_article'; OUT.mkdir(exist_ok=True)
FIG = ICI.parents[1] / 'docs' / '02_livrables' / 'article' / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
TEX = ICI.parents[1] / 'docs' / '02_livrables' / 'article' / 'results_en.tex'
RNG_SEED, NBOOT = 42, 2000

# ---------------------------------------------------------------- style (palette de référence validée)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17'
INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 150, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans',
                     'pdf.fonttype': 42})
COL1, COL2 = 3.45, 7.1

NAMES = {'otsu': 'Otsu', 'rf': 'Random Forest', 'cnn': 'Simple CNN', 'unet': 'U-Net', 'unetpp': 'U-Net++',
         'yolo': 'YOLO11n-seg', 'yolopre': 'YOLO11n-seg (COCO)', 'unetmatch': 'U-Net (param.-matched)',
         'unet256': 'U-Net (256 px)', 'unetpp256': 'U-Net++ (256 px)',
         'smpunet_r18scratch': 'U-Net-R18 (scratch)', 'smpunet_r18pre': 'U-Net-R18 (ImageNet)',
         'smpunetpp_r18pre': 'U-Net++-R18 (ImageNet)'}
MAIN = ['otsu', 'rf', 'cnn', 'unet', 'unetpp', 'yolo']
CONTROLLED = ['unet', 'unetmatch', 'unetpp', 'unet256', 'unetpp256', 'smpunet_r18scratch', 'smpunet_r18pre',
              'smpunetpp_r18pre', 'yolo', 'yolopre']


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf'); fig.savefig(FIG / f'{name}.png', dpi=200); plt.close(fig)


# ---------------------------------------------------------------- données
df, X128, Y128 = L.load_data(128)
REF = L.reference_run()
assert 'group_aHash16' in df.columns, 'Le run de référence doit être le run au découpage strict.'
S = L.splits(df)
OLD = next(r for r in sorted((ICI.parent / 'medvision_resultats').glob('standard_*'))
           if 'group_aHash16' not in pd.read_csv(r / 'partitions.csv', nrows=1, encoding='utf-8-sig').columns)
old_df = pd.read_csv(OLD / 'partitions.csv', encoding='utf-8-sig').set_index('id').loc[df.id].reset_index()
print('Run strict :', REF.name, '| ancien run :', OLD.name)

_cache = {}


def data_for(size):
    if size not in _cache:
        _, X, Y = L.load_data(size); _cache[size] = (X, Y)
    return _cache[size]


def dice_all_images(Y, P):
    d = L.batch_metrics(Y, P).Dice.to_numpy().copy()
    empty = ~Y.reshape(len(Y), -1).any(1)
    d[empty] = (P.reshape(len(P), -1).sum(1)[empty] == 0).astype(float)
    return d


def image_level(Y, P):
    pos_true = Y.reshape(len(Y), -1).any(1); pos_pred = P.reshape(len(P), -1).any(1)
    sens = (pos_pred & pos_true).sum() / max(pos_true.sum(), 1)
    spec = (~pos_pred & ~pos_true).sum() / max((~pos_true).sum(), 1)
    return float(sens), float(spec)


# ---------------------------------------------------------------- évaluation de chaque run
def evaluate(job):
    meta = json.loads((L.RUNS / f'{job}.json').read_text(encoding='utf-8'))
    z = np.load(L.RUNS / f'{job}.npz')
    X, Y = data_for(meta['size'])
    Yva, Yte = Y[S['val']], Y[S['test']]
    thr = meta['threshold']
    Pva, Pte = z['val_prob'].astype(np.float32) >= thr, z['test_prob'].astype(np.float32) >= thr
    les = Yte.reshape(len(Yte), -1).any(1)
    per = L.batch_metrics(Yte, Pte)
    scale = (meta['size'] / 128) ** 2
    areas = [0, 10, 25, 50, 100, 200, 400]
    best_a = max(areas, key=lambda a: (dice_all_images(Yva, L.postprocess(Pva, int(a * scale))).mean(), -a))
    Ppost = L.postprocess(Pte, int(best_a * scale))
    per_post = L.batch_metrics(Yte, Ppost)
    sens, spec = image_level(Yte, Pte); sens2, spec2 = image_level(Yte, Ppost)
    gt = [L.gt_instances(y) for y in Yte]
    inst_file = L.RUNS / f'{job}_instances.pkl'
    if inst_file.exists():
        size = meta['size']
        raw = pickle.loads(inst_file.read_bytes())
        inst = [[(np.unpackbits(m)[:size * size].reshape(size, size).astype(bool), s) for m, s in il] for il in raw]
    else:
        prob = z['test_prob'].astype(np.float32)
        inst = [L.instances_from_prob(p, thr) for p in prob]
    ap = L.mask_map(inst, gt)
    fam = meta['family']
    row = {'job': job, 'family': fam, 'method': NAMES.get(fam, fam), 'seed': meta['seed'], 'size': meta['size'],
           'Dice': per.Dice[les].mean(), 'IoU': per.IoU[les].mean(), 'Precision': per.Precision[les].mean(),
           'Recall': per.Recall[les].mean(), **ap, 'FA': 100 * Pte[~les].reshape((~les).sum(), -1).any(1).mean(),
           'Sens': sens, 'Spec': spec, 'DiceAll': dice_all_images(Yte, Pte).mean(), 'min_area': best_a,
           'Dice_post': per_post.Dice[les].mean(), 'FA_post': 100 * Ppost[~les].reshape((~les).sum(), -1).any(1).mean(),
           'Sens_post': sens2, 'Spec_post': spec2, 'DiceAll_post': dice_all_images(Yte, Ppost).mean(),
           'val_Dice': L.batch_metrics(Yva, Pva).Dice[Yva.reshape(len(Yva), -1).any(1)].mean(),
           'params_M': meta.get('params', 0) / 1e6, 'train_s': meta.get('train_time', np.nan),
           'latency_ms': meta.get('latency_ms', np.nan), 'epochs': meta.get('epochs_run', np.nan),
           'hp': json.dumps(meta.get('hp', {}))}
    per_img = pd.DataFrame({'job': job, 'family': fam, 'seed': meta['seed'], 'idx': S['test'],
                            'group': df.group.to_numpy()[S['test']], 'classe': df.classe.to_numpy()[S['test']],
                            'Dice': per.Dice.to_numpy(), 'gt_area': per.gt_area.to_numpy() / scale})
    return row, per_img, (Pte, meta)


rows, pers, preds = [], [], {}
for f in sorted(L.RUNS.glob('*.json')):
    job = f.stem
    if not (L.RUNS / f'{job}.npz').exists():
        continue
    r, p, pr = evaluate(job)
    rows.append(r); pers.append(p); preds[job] = pr
R = pd.DataFrame(rows); PER = pd.concat(pers, ignore_index=True)
R.to_csv(OUT / 'runs_metrics.csv', index=False); PER.to_csv(OUT / 'test_per_image_all_runs.csv', index=False)
print(R.groupby('family')[['Dice', 'FA', 'Sens', 'Spec']].agg(['mean', 'std', 'count']).round(3))

AGG_COLS = ['Dice', 'IoU', 'Precision', 'Recall', 'mAP50', 'mAP50-95', 'FA', 'Sens', 'Spec', 'DiceAll', 'Dice_post',
            'FA_post', 'Sens_post', 'Spec_post', 'DiceAll_post', 'val_Dice', 'params_M', 'train_s', 'latency_ms']
AG = R.groupby('family')[AGG_COLS].agg(['mean', 'std', 'count'])
AG.to_csv(OUT / 'summary_by_family.csv')


def has(f):
    return f in AG.index


# ---------------------------------------------------------------- statistiques appariées
rng = np.random.default_rng(RNG_SEED)


def paired(fa, fb):
    """Différence de Dice A - B sur les images de test avec lésion, appariée par image."""
    a = PER[PER.family == fa]; b = PER[PER.family == fb]
    seeds = sorted(set(a.seed) & set(b.seed))
    if not seeds:
        return None
    les = df.classe.to_numpy()[S['test']] != 'normal'
    groups = df.group.to_numpy()[S['test']][les]
    ug = np.unique(groups); gidx = [np.flatnonzero(groups == g) for g in ug]
    per_seed = []
    for s in seeds:
        da = a[a.seed == s].Dice.to_numpy()[les]; db = b[b.seed == s].Dice.to_numpy()[les]
        per_seed.append(da - db)
    D = np.stack(per_seed)                         # graines x images
    dmean = D.mean(0)                              # différence moyennée sur les graines, par image
    boots = []
    for _ in range(NBOOT):
        pick = np.concatenate([gidx[k] for k in rng.integers(len(ug), size=len(ug))])
        boots.append(dmean[pick].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p42 = wilcoxon(D[0])[1] if np.any(D[0] != 0) else 1.0
    pall = wilcoxon(dmean)[1] if np.any(dmean != 0) else 1.0
    seed_diffs = D.mean(1)
    return {'fa': fa, 'fb': fb, 'A': NAMES[fa], 'B': NAMES[fb], 'n_seeds': len(seeds), 'n_images': int(les.sum()),
            'diff_mean': float(dmean.mean()), 'ci_lo': float(lo), 'ci_hi': float(hi),
            'seed_diff_mean': float(seed_diffs.mean()), 'seed_diff_sd': float(seed_diffs.std(ddof=1)) if len(seeds) > 1 else np.nan,
            'seeds_A_better': int((seed_diffs > 0).sum()), 'p_wilcoxon_seed42': float(p42), 'p_wilcoxon_seedavg': float(pall),
            'images_A_better_pct': float(100 * (dmean > 0).mean())}


PAIRS = [(a, b) for a, b in [('unetpp', 'unet'), ('unetpp', 'unetmatch'), ('unetpp', 'cnn'), ('unetpp', 'rf'),
                             ('unetpp', 'yolo'), ('unetpp', 'otsu'), ('unetpp256', 'unet256'),
                             ('smpunet_r18pre', 'smpunet_r18scratch'), ('yolopre', 'yolo'),
                             ('smpunetpp_r18pre', 'smpunet_r18pre')] if has(a) and has(b)]
PT = pd.DataFrame([p for p in (paired(a, b) for a, b in PAIRS) if p])
PT.to_csv(OUT / 'paired_tests.csv', index=False)
print(PT.round(4).to_string())

# ---------------------------------------------------------------- fuite : ancien découpage (empreinte 16x16)
N = np.load(L.RUNS / 'ncc_all.npy'); Hd = np.load(L.RUNS / 'phash_dist.npy')
old_tr = np.flatnonzero(old_df.split.to_numpy() == 'train')
LEAK = {}
for part in ('val', 'test'):
    idx = np.flatnonzero(old_df.split.to_numpy() == part)
    LEAK[part] = pd.DataFrame({'idx': idx, 'ncc': N[np.ix_(idx, old_tr)].max(1), 'ham': Hd[np.ix_(idx, old_tr)].min(1),
                               'leaky': [bool(set(df.group[old_tr]) & {df.group[i]}) for i in idx]})
leak_counts = pd.DataFrame([{'rule': r, 'val': int(f(LEAK['val']).sum()), 'test': int(f(LEAK['test']).sum())} for r, f in [
    ('pHash Hamming <= 4', lambda d: d.ham <= 4), ('pHash Hamming <= 10', lambda d: d.ham <= 10),
    ('NCC >= 0.95', lambda d: d.ncc >= 0.95), ('NCC >= 0.90', lambda d: d.ncc >= 0.90),
    ('Union (strict-group rule)', lambda d: d.leaky)]])
leak_counts.to_csv(OUT / 'leakage_counts_old_split.csv', index=False)
strict_tr = S['train']
resid = {part: int(sum(bool(set(df.group[strict_tr]) & {df.group[i]}) for i in S[part])) for part in ('val', 'test')}
print(leak_counts, '\nfuites résiduelles découpage strict :', resid)

old_per = pd.read_csv(OLD / 'test_par_image.csv', encoding='utf-8-sig')
leaky_ids = set(df.id[LEAK['test'].idx[LEAK['test'].leaky]])
old_per['leaky'] = old_per.id.isin(leaky_ids)
infl = []
for m, g in old_per.groupby('modele', sort=False):
    les = g[g.classe != 'normal']
    infl.append({'method': {'CNN simple': 'Simple CNN', 'YOLO-seg': 'YOLO11n-seg'}.get(m, m),
                 'Dice_all_test': les.Dice.mean(), 'Dice_clean': les[~les.leaky].Dice.mean(),
                 'Dice_leaky': les[les.leaky].Dice.mean(), 'n_clean': int((~les.leaky).sum()), 'n_leaky': int(les.leaky.sum())})
INF = pd.DataFrame(infl).sort_values('Dice_all_test', ascending=False)
INF.to_csv(OUT / 'inflation_old_split.csv', index=False)
print(INF.round(3).to_string())

# ---------------------------------------------------------------- FIGURES (anglais)
# F1 exemples
fig, axs = plt.subplots(3, 4, figsize=(COL1, 2.75))
rs = np.random.default_rng(3)
for r, c in enumerate(['benign', 'malignant', 'normal']):
    ids = rs.choice(S['train'][df.classe.to_numpy()[S['train']] == c], 2, replace=False)
    for k, i in enumerate(ids):
        axs[r, 2 * k].imshow(X128[i]); axs[r, 2 * k + 1].imshow(Y128[i], cmap='gray', vmin=0, vmax=1)
        axs[r, 2 * k].set_title(c.capitalize(), fontsize=7, pad=2); axs[r, 2 * k + 1].set_title('Mask', fontsize=7, pad=2)
for a in axs.ravel():
    a.axis('off')
fig.subplots_adjust(wspace=0.05, hspace=0.25); save(fig, 'fig_examples')

# F2 fuite
fig = plt.figure(figsize=(COL2, 2.1))
gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 1, 1, 1.0], wspace=0.25)
ax = fig.add_subplot(gs[0])
t = LEAK['test']
ax.scatter(t.ham[~t.leaky], t.ncc[~t.leaky], s=12, color=BLUE, edgecolor='white', linewidth=0.5, label='no near-duplicate in train')
ax.scatter(t.ham[t.leaky], t.ncc[t.leaky], s=12, color=ORANGE, edgecolor='white', linewidth=0.5, label='near-duplicate in train')
ax.axhline(0.95, color=INK2, lw=0.8, ls='--'); ax.axvline(10, color=INK2, lw=0.8, ls='--')
ax.set_xlabel('min. pHash Hamming distance to train'); ax.set_ylabel('max. shift-tolerant NCC to train')
ax.set_title('Original split: each test image vs. training set'); ax.legend(loc='lower left', frameon=False)
pairs = [(int(t.idx[t.leaky].iloc[0]), None), (None, None)]
# deux exemples : un doublon exact et un doublon à masques incohérents (Dice des masques le plus faible)
cand = []
for i in t.idx[t.leaky]:
    j = old_tr[np.argmax(N[i, old_tr])]
    yi, yj = Y128[i].astype(bool), Y128[j].astype(bool)
    d = 2 * (yi & yj).sum() / max(yi.sum() + yj.sum(), 1) if (yi.any() or yj.any()) else 1.0
    cand.append((i, j, d, N[i, j]))
cand = sorted(cand, key=lambda c: -c[3])
ex = [cand[0], min(cand, key=lambda c: c[2])]
sub = gs[1:].subgridspec(2, 3, wspace=0.05, hspace=0.3)
for r, (i, j, d, ncc) in enumerate(ex):
    for k, (img, title) in enumerate([(i, f'test ({df.classe[i]})'), (j, f'train ({df.classe[j]})')]):
        a = fig.add_subplot(sub[r, k]); a.imshow(X128[img]); a.contour(Y128[img], [.5], colors=[AQUA], linewidths=0.8)
        a.set_title(title, fontsize=6.5, pad=2); a.axis('off')
    a = fig.add_subplot(sub[r, 2]); a.axis('off')
    a.text(0, 0.5, f'NCC = {ncc:.3f}\nmask Dice = {d:.2f}', fontsize=7, va='center')
save(fig, 'fig_leakage')

# F3 Dice val / test multi-graines
fams = [f for f in MAIN if has(f)]
fig, ax = plt.subplots(figsize=(COL1, 2.2))
for k, f in enumerate(fams):
    sub_ = R[R.family == f]
    for off, col, colr in [(-0.13, 'val_Dice', BLUE), (0.13, 'Dice', ORANGE)]:
        ax.scatter(np.full(len(sub_), k + off), sub_[col], s=7, color=colr, alpha=0.45, linewidth=0)
        ax.errorbar(k + off, sub_[col].mean(), yerr=sub_[col].std(ddof=1) if len(sub_) > 1 else 0, fmt='o', ms=4,
                    color=colr, capsize=2, lw=1)
ax.scatter([], [], color=BLUE, label='validation'); ax.scatter([], [], color=ORANGE, label='test')
ax.set_xticks(range(len(fams))); ax.set_xticklabels([NAMES[f] for f in fams], rotation=25, ha='right')
ax.set_ylabel('Mean Dice (lesion images)'); ax.set_ylim(0, 1); ax.legend(frameon=False, ncol=2, loc='upper left')
ax.set_title('Mean ± s.d. over seeds (dots: individual seeds)'); save(fig, 'fig_dice_seeds')

# F4 distribution par image (graine 42) + par classe
p42 = PER[(PER.seed == 42) & PER.family.isin(fams)]
fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.2), gridspec_kw={'width_ratios': [1.3, 1]})
data = [p42[(p42.family == f) & (p42.classe != 'normal')].Dice.dropna() for f in fams]
bp = axs[0].boxplot(data, widths=0.5, showmeans=True, patch_artist=True,
                    medianprops={'color': INK, 'lw': 1}, meanprops={'marker': 'D', 'markerfacecolor': ORANGE, 'markeredgecolor': 'white', 'markersize': 4},
                    flierprops={'markersize': 3, 'markeredgecolor': INK2})
for b in bp['boxes']:
    b.set(facecolor='#cce3fd', edgecolor=BLUE, lw=0.8)
axs[0].set_xticks(range(1, len(fams) + 1)); axs[0].set_xticklabels([NAMES[f] for f in fams], rotation=25, ha='right')
axs[0].set_ylabel('Dice per test image'); axs[0].set_title('Per-image Dice (seed 42; diamond: mean)')
w = 0.36
for k, (c, col) in enumerate([('benign', BLUE), ('malignant', ORANGE)]):
    vals = [p42[(p42.family == f) & (p42.classe == c)].Dice.mean() for f in fams]
    axs[1].bar(np.arange(len(fams)) + (k - 0.5) * w, vals, w * 0.92, color=col, label=c)
axs[1].set_xticks(range(len(fams))); axs[1].set_xticklabels([NAMES[f] for f in fams], rotation=25, ha='right')
axs[1].set_ylim(0, 1); axs[1].set_ylabel('Mean Dice'); axs[1].set_title('Mean Dice by lesion class (seed 42)')
axs[1].legend(frameon=False, ncol=2, loc='upper right'); save(fig, 'fig_boxplot_class')

# F5 matrices de confusion pixel (graine 42)
jobs42 = {f: f'{f}_s42' if f != 'otsu' else 'otsu' for f in fams}
fig, axs = plt.subplots(1, len(fams), figsize=(COL2, 1.55))
Yte = Y128[S['test']].astype(bool)
for a, f in zip(np.atleast_1d(axs), fams):
    P = preds[jobs42[f]][0]
    tn, fp = ((~Yte) & ~P).sum(), ((~Yte) & P).sum(); fn, tp = (Yte & ~P).sum(), (Yte & P).sum()
    cm = np.array([[tn, fp], [fn, tp]], float); cm /= cm.sum(1, keepdims=True)
    a.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            a.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=7, color='white' if cm[i, j] > .55 else INK)
    a.set_xticks([0, 1]); a.set_xticklabels(['Bg', 'Les.']); a.set_yticks([0, 1]); a.set_yticklabels(['Bg', 'Les.'])
    a.set_title(NAMES[f], fontsize=7); a.grid(False); a.set_xlabel('Predicted', fontsize=6.5)
np.atleast_1d(axs)[0].set_ylabel('Reference', fontsize=6.5)
save(fig, 'fig_confusion')

# F6 taille des lésions (terciles), moyenne sur graines
les_idx = PER.classe != 'normal'
area = PER[les_idx & (PER.job == jobs42['unetpp'])].set_index('idx').gt_area
terc = pd.qcut(area.rank(method='first'), 3, labels=['small', 'medium', 'large'])
fig, ax = plt.subplots(figsize=(COL1, 2.0))
for k, (f, col) in enumerate([(f, c) for f, c in zip(['unetpp', 'unet', 'yolo', 'rf'], [BLUE, ORANGE, AQUA, YELLOW]) if has(f)]):
    sub_ = PER[(PER.family == f) & les_idx].copy(); sub_['t'] = sub_.idx.map(terc)
    m = sub_.groupby(['seed', 't'], observed=True).Dice.mean().unstack()
    ax.errorbar(np.arange(3) + (k - 1.5) * 0.08, m.mean(), yerr=m.std(ddof=1) if len(m) > 1 else None, marker='o', ms=4,
                lw=1.4, capsize=2, color=col, label=NAMES[f])
ax.set_xticks(range(3)); ax.set_xticklabels(['small', 'medium', 'large']); ax.set_xlabel('Lesion-area tercile (test)')
ax.set_ylabel('Mean Dice'); ax.set_ylim(0, 1); ax.legend(frameon=False, ncol=2, loc='lower right'); save(fig, 'fig_size')

# F7 galerie qualitative (graine 42) : 2 aléatoires + 2 pires U-Net++
p_unetpp = PER[PER.job == jobs42['unetpp']].reset_index(drop=True)
les_pos = np.flatnonzero(p_unetpp.classe != 'normal')
worst = les_pos[np.argsort(p_unetpp.Dice.to_numpy()[les_pos])[:2]]
picks = list(np.random.default_rng(7).choice(np.setdiff1d(les_pos, worst), 2, replace=False)) + list(worst)
Xte = X128[S['test']]
fig, axs = plt.subplots(len(picks), len(fams) + 1, figsize=(COL2, 1.25 * len(picks)))
for r, i in enumerate(picks):
    axs[r, 0].imshow(Xte[i]); axs[r, 0].contour(Yte[i], [.5], colors=[AQUA], linewidths=0.9)
    axs[r, 0].set_title(f'Reference ({p_unetpp.classe[i]})', fontsize=6.5, pad=2)
    for c, f in enumerate(fams, 1):
        P = preds[jobs42[f]][0][i]
        axs[r, c].imshow(Xte[i]); axs[r, c].contour(Yte[i], [.5], colors=[AQUA], linewidths=0.7)
        if P.any():
            axs[r, c].contour(P.astype(float), [.5], colors=[ORANGE], linewidths=0.9)
        d = PER[(PER.job == jobs42[f])].Dice.to_numpy()[i]
        axs[r, c].set_title(f'{NAMES[f]}: {d:.2f}', fontsize=6.5, pad=2)
for a in axs.ravel():
    a.axis('off')
fig.subplots_adjust(wspace=0.04, hspace=0.18); save(fig, 'fig_gallery')

# F8 coûts
cost = AG.loc[[f for f in MAIN if has(f)]]
fig, axs = plt.subplots(1, 3, figsize=(COL2, 1.8), sharey=True)
for a, (col, title) in zip(axs, [('params_M', 'Parameters (M)'), ('train_s', 'Final training time (s)'), ('latency_ms', 'CPU latency (ms/image)')]):
    vals = cost[(col, 'mean')]
    a.barh(range(len(vals)), vals, color=BLUE, height=0.6)
    for k, v in enumerate(vals):
        a.text(v, k, f' {v:.2f}' if v < 10 else f' {v:.0f}', va='center', fontsize=6.5, color=INK)
    a.set_title(title); a.set_yticks(range(len(vals))); a.set_yticklabels([NAMES[f] for f in vals.index]); a.invert_yaxis()
    a.grid(axis='y', visible=False); a.set_xlim(0, vals.max() * 1.3)
save(fig, 'fig_cost')

# F9 seuil de surface minimale : avant / après
fig, axs = plt.subplots(1, 2, figsize=(COL2, 1.9))
fl = [f for f in fams if f != 'otsu'] + (['yolopre'] if has('yolopre') else [])
y = np.arange(len(fl))
for a, (b, p, title, xl) in zip(axs, [('FA', 'FA_post', 'False alarms on normal test images', '% of normal images'),
                                       ('DiceAll', 'DiceAll_post', 'Dice over all test images (empty=1 if correct)', 'Mean Dice')]):
    before, after = AG.loc[fl, (b, 'mean')].to_numpy(), AG.loc[fl, (p, 'mean')].to_numpy()
    for k in range(len(fl)):
        a.plot([before[k], after[k]], [k, k], color=GRID, lw=2, zorder=1)
    a.scatter(before, y, color=BLUE, s=18, zorder=2, label='no post-processing')
    a.scatter(after, y, color=ORANGE, s=18, zorder=3, label='min. area tuned on validation')
    a.set_yticks(y); a.set_yticklabels([NAMES[f] for f in fl]); a.invert_yaxis(); a.set_title(title); a.set_xlabel(xl)
axs[1].set_yticklabels([]); axs[0].legend(frameon=False, loc='lower left', fontsize=6.5)
save(fig, 'fig_minarea')

# F10 comparaisons contrôlées
cl = [f for f in CONTROLLED if has(f)]
fig, ax = plt.subplots(figsize=(COL1, 2.5))
for k, f in enumerate(cl):
    sub_ = R[R.family == f]
    col = ORANGE if f in ('unetpp', 'unetpp256', 'smpunetpp_r18pre') else (AQUA if f.startswith('yolo') else BLUE)
    ax.scatter(sub_.Dice, np.full(len(sub_), k), s=8, color=col, alpha=0.45, linewidth=0)
    ax.errorbar(sub_.Dice.mean(), k, xerr=sub_.Dice.std(ddof=1) if len(sub_) > 1 else None, fmt='o', ms=4, color=col, capsize=2, lw=1)
    ax.text(1.0, k, f'n={len(sub_)}', fontsize=6, va='center', ha='right', color=INK2)
ax.set_yticks(range(len(cl))); ax.set_yticklabels([NAMES[f] for f in cl]); ax.invert_yaxis()
ax.set_xlim(0.2, 1.0); ax.set_xlabel('Test Dice (lesion images)'); ax.set_title('Controlled comparisons (mean ± s.d.)')
save(fig, 'fig_controlled')

# F11 courbes d'apprentissage (graine 42)
fig, axs = plt.subplots(1, 2, figsize=(COL2, 1.8))
for f, col in [('unet', ORANGE), ('unetpp', BLUE), ('cnn', AQUA)]:
    if not has(f):
        continue
    h = pd.DataFrame(json.loads((L.RUNS / f'{f}_s42.json').read_text())['history'])
    axs[0].plot(h.epoch, h.train_loss, color=col, lw=1.4, label=f'{NAMES[f]} train')
    axs[0].plot(h.epoch, h.val_loss, color=col, lw=1.4, ls='--', label=f'{NAMES[f]} val.')
    axs[1].plot(h.epoch, h.val_dice, color=col, lw=1.4, label=NAMES[f])
axs[0].set_xlabel('Epoch'); axs[0].set_ylabel('Loss'); axs[0].legend(frameon=False, ncol=2, fontsize=6)
axs[1].set_xlabel('Epoch'); axs[1].set_ylabel('Validation Dice'); axs[1].set_ylim(0, 1); axs[1].legend(frameon=False)
save(fig, 'fig_curves')

# ---------------------------------------------------------------- LaTeX
def f3(x):
    return '--' if pd.isna(x) else f'{x:.3f}'


def ms(f, col, d=3):
    m, s, n = AG.loc[f, (col, 'mean')], AG.loc[f, (col, 'std')], AG.loc[f, (col, 'count')]
    if pd.isna(m):
        return '--'
    return f'{m:.{d}f}' + (f'\\,$\\pm$\\,{s:.{d}f}' if n > 1 and not pd.isna(s) else '')


Ltex = ['% Généré par deep-learning/experiences_article/analyse.py — ne pas modifier à la main.']
mac = lambda k, v: Ltex.append(f'\\newcommand{{\\{k}}}{{{v}}}')


def table(name, header, rows_, align):
    Ltex.append(f'\\newcommand{{\\{name}}}{{%')
    Ltex.append(f'\\begin{{tabular}}{{{align}}}\\toprule')
    Ltex.append(' & '.join(header) + r' \\ \midrule')
    for r_ in rows_:
        Ltex.append(' & '.join(r_) + r' \\')
    Ltex.append(r'\bottomrule\end{tabular}}')


DIG = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))


def slug(s):
    s = s.replace('++', 'pp').replace('_', ' ').replace('-', ' ').replace('(', ' ').replace(')', ' ')
    s = ''.join(DIG.get(ch, ch) for ch in s)
    return ''.join(w[:1].upper() + w[1:] for w in s.split() if w).replace('.', '')
for f in AG.index:
    for col, nm in [('Dice', 'Dice'), ('IoU', 'IoU'), ('Recall', 'Rec'), ('Precision', 'Prec'), ('FA', 'FA'),
                    ('FA_post', 'FApost'), ('Sens', 'Sens'), ('Spec', 'Spec'), ('Sens_post', 'Senspost'),
                    ('Spec_post', 'Specpost'), ('DiceAll', 'DiceAll'), ('DiceAll_post', 'DiceAllpost'),
                    ('latency_ms', 'Lat'), ('params_M', 'Params'), ('mAP50', 'APfifty')]:
        d = 1 if col in ('FA', 'FA_post', 'latency_ms') else (2 if col == 'params_M' else 3)
        mac(f'r{nm}{slug(f)}', ms(f, col, d))
    mac(f'rN{slug(f)}', int(AG.loc[f, ('Dice', 'count')]))
mac('rNtrain', len(S['train'])); mac('rNval', len(S['val'])); mac('rNtest', len(S['test']))
mac('rNtestLes', int((df.classe.to_numpy()[S['test']] != 'normal').sum())); mac('rNtestNorm', int((df.classe.to_numpy()[S['test']] == 'normal').sum()))
mac('rNgroups', df.group.nunique()); mac('rNgroupsOld', df.group_aHash16.nunique())
mac('rNmulti', int((df.group.value_counts() > 1).sum())); mac('rNimgMulti', int(df.group.value_counts()[df.group.value_counts() > 1].sum()))
mac('rNmixed', int((df.groupby('group').classe.nunique() > 1).sum()))
mac('rLeakTest', int(LEAK['test'].leaky.sum())); mac('rLeakVal', int(LEAK['val'].leaky.sum()))
mac('rLeakTestPct', f"{100 * LEAK['test'].leaky.mean():.0f}")
mac('rResidTest', resid['test']); mac('rResidVal', resid['val'])
for _, p in PT.iterrows():
    k = slug(p.fa) + 'vs' + slug(p.fb)
    mac(f'pD{k}', f'{p.diff_mean:+.3f}'); mac(f'pLo{k}', f'{p.ci_lo:+.3f}'); mac(f'pHi{k}', f'{p.ci_hi:+.3f}')
    mac(f'pP{k}', '<0.001' if p.p_wilcoxon_seedavg < 1e-3 else f'{p.p_wilcoxon_seedavg:.3f}')
    mac(f'pSeeds{k}', f'{int(p.seeds_A_better)}/{int(p.n_seeds)}')
iu = INF.set_index('method')
for m in iu.index:
    k = slug(m)
    mac(f'iAll{k}', f3(iu.loc[m, 'Dice_all_test'])); mac(f'iClean{k}', f3(iu.loc[m, 'Dice_clean'])); mac(f'iLeaky{k}', f3(iu.loc[m, 'Dice_leaky']))
mac('iNclean', int(INF.n_clean.iloc[0])); mac('iNleaky', int(INF.n_leaky.iloc[0]))

table('tabMain', ['Method', 'Seeds', 'Dice', 'IoU', 'Precision', 'Recall', 'AP$_{50}$', 'AP$_{50:95}$'],
      [[NAMES[f], str(int(AG.loc[f, ('Dice', 'count')])), ms(f, 'Dice'), ms(f, 'IoU'), ms(f, 'Precision'),
        ms(f, 'Recall'), ms(f, 'mAP50'), ms(f, 'mAP50-95')] for f in MAIN if has(f)], 'lccccccc')
table('tabImage', ['Method', 'Min.\\ area', 'FA (\\%)', 'FA post (\\%)', 'Sens.', 'Spec.', 'Spec.\\ post', 'Dice post'],
      [[NAMES[f], f"{int(R[R.family == f].min_area.median())}", ms(f, 'FA', 1), ms(f, 'FA_post', 1), ms(f, 'Sens'),
        ms(f, 'Spec'), ms(f, 'Spec_post'), ms(f, 'Dice_post')] for f in MAIN + ['yolopre'] if has(f)], 'lccccccc')
table('tabPaired', ['Comparison (A $-$ B)', 'Seeds', '$\\Delta$Dice', '95\\% CI (paired group bootstrap)', '$p$ (Wilcoxon)', 'A better'],
      [[f'{p.A} $-$ {p.B}', str(int(p.n_seeds)), f'{p.diff_mean:+.3f}', f'[{p.ci_lo:+.3f}; {p.ci_hi:+.3f}]',
        '$<$0.001' if p.p_wilcoxon_seedavg < 1e-3 else f'{p.p_wilcoxon_seedavg:.3f}', f'{int(p.seeds_A_better)}/{int(p.n_seeds)} seeds']
       for _, p in PT.iterrows()], 'lccccc')
table('tabControlled', ['Variant', 'Size', 'Params (M)', 'Seeds', 'Test Dice', 'FA (\\%)', 'ms/img'],
      [[NAMES[f], str(int(R[R.family == f]['size'].iloc[0])), ms(f, 'params_M', 2), str(int(AG.loc[f, ('Dice', 'count')])),
        ms(f, 'Dice'), ms(f, 'FA', 1), ms(f, 'latency_ms', 1)] for f in CONTROLLED if has(f)], 'lcccccc')
table('tabLeak', ['Near-duplicate rule (nearest training image)', 'Validation', 'Test'],
      [[r['rule'], str(r['val']), str(r['test'])] for _, r in leak_counts.iterrows()], 'lcc')
table('tabInflation', ['Method', f'All ({int(INF.n_clean.iloc[0] + INF.n_leaky.iloc[0])})', f'Clean ({int(INF.n_clean.iloc[0])})', f'Leaky ({int(INF.n_leaky.iloc[0])})'],
      [[r.method, f3(r.Dice_all_test), f3(r.Dice_clean), f3(r.Dice_leaky)] for r in INF.itertuples()], 'lccc')
table('tabCost', ['Method', 'Params (M)', 'Train (s)', 'Latency (ms)'],
      [[NAMES[f], ms(f, 'params_M', 2), ms(f, 'train_s', 0), ms(f, 'latency_ms', 1)] for f in MAIN if has(f)], 'lccc')
split_old = old_df.groupby(['split', 'classe']).size().unstack(); split_new = df.groupby(['split', 'classe']).size().unstack()
table('tabSplits', ['Set', 'Benign', 'Malignant', 'Normal', 'Total'],
      [[f'{nm} ({s})', *[str(int(t.loc[s, c])) for c in ('benign', 'malignant', 'normal')], str(int(t.loc[s].sum()))]
       for nm, t in [('original', split_old), ('strict', split_new)] for s in ('train', 'val', 'test')], 'lcccc')
hp = json.loads(pd.read_csv(REF / 'selection_validation.csv', encoding='utf-8-sig').set_index('Modèle').loc['U-Net++', 'Hyperparamètres retenus'])
mac('rHPunetpp', f"lr={hp['lr']}, loss={hp['loss'].replace('_', '+')}, base width={hp['base']}")
hpu = json.loads(pd.read_csv(REF / 'selection_validation.csv', encoding='utf-8-sig').set_index('Modèle').loc['U-Net', 'Hyperparamètres retenus'])
mac('rHPunet', f"lr={hpu['lr']}, loss={hpu['loss'].replace('_', '+')}, base width={hpu['base']}")
if has('unetmatch'):
    mac('rMatchBase', json.loads(R[R.family == 'unetmatch'].hp.iloc[0])['base'])
TEX.write_text('\n'.join(Ltex) + '\n', encoding='utf-8')
print('LaTeX :', TEX, '| figures :', FIG)
