"""Campagne d'expériences MedVision (reprenable).

Exemples :
    python run.py --list                                   # groupes et configurations
    python run.py --group E1_resolution --seeds 42         # étude de résolution
    python run.py --group E5_ablation --seeds 42 43 44 --only U0_bce_dice,ARA_full
    python run.py --group E3_losses --seeds 42 --size 256  # impose la résolution
    python run.py --smoke                                  # test de fumée de TOUTES les configurations (CPU, minutes)
    python run.py --fold 0 --group E5_ablation --only U0_bce_dice,ARA_full   # validation croisée (pli 0 sur 5)
Les runs terminés (meta.json avec 'summary') sont sautés. Résultats : results/<groupe>/<nom>/seed<k>/
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))

from mvr import experiments as E          # noqa: E402
from mvr import train as T                # noqa: E402
from mvr import classical as C            # noqa: E402


def done(run_dir: Path):
    f = run_dir / 'meta.json'
    return f.exists() and 'summary' in json.loads(f.read_text(encoding='utf-8'))


def run_one(cfg, seed, run_dir, device):
    arch = cfg['arch']
    if arch == 'otsu':
        return C.run_otsu(cfg, seed, run_dir)
    if arch == 'rf':
        return C.run_rf(cfg, seed, run_dir)
    if arch == 'yolo':
        return C.run_yolo(cfg, seed, run_dir, device)
    return T.train_one(cfg, seed, run_dir, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', action='append', default=[])
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--only', default='')
    ap.add_argument('--size', type=int, default=None)
    ap.add_argument('--results', default=str(ICI / 'results'))
    ap.add_argument('--device', default=None)
    ap.add_argument('--epochs', type=int, default=None, help="surcharge du nombre maximal d'époques")
    ap.add_argument('--base', type=int, default=None, help='surcharge de la largeur initiale (runs CPU préliminaires)')
    ap.add_argument('--patience', type=int, default=None)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='2 époques, toutes les configurations, résultats dans results_smoke/')
    ap.add_argument('--fold', type=int, default=None,
                    help='validation croisée par groupes : partition splits/cv5/partition_fold<k>.csv, résultats dans '
                         '<results-cv>/fold<k>/ ; résolution et paramètres ARA repris de la sélection sur validation de --results')
    ap.add_argument('--results-cv', default=str(ICI / 'results_cv'))
    a = ap.parse_args()
    results = Path(a.results)
    selection = results                  # où lire la résolution (E1) et les paramètres ARA (E4) retenus
    if a.smoke:
        results = selection = ICI / 'results_smoke'
    if a.fold is not None:
        part = ICI / 'splits' / 'cv5' / f'partition_fold{a.fold}.csv'
        if not part.exists():
            ap.error(f'{part} absent : python make_cv_splits.py')
        os.environ['MVR_PARTITION'] = str(part)          # lu par mvr.data.load_busi (entraînement et évaluation)
        results = Path(a.results_cv) / f'fold{a.fold}'
    groups, R, ara = E.groups(selection, a.size)
    if a.list:
        print(f'Résolution de travail : {R} | ARA : {ara}')
        for g, items in groups.items():
            print(f'{g}: ' + ', '.join(n for n, _ in items))
        return
    todo = a.group or (list(groups) if a.smoke else [])
    if not todo:
        ap.error('préciser --group (ou --smoke)')
    only = set(filter(None, a.only.split(',')))
    failures = []
    for g in todo:
        for name, cfg in groups[g]:
            if only and name not in only:
                continue
            if a.smoke:
                cfg = dict(cfg, epochs=2, patience=2, size=min(cfg['size'], 64) if cfg['arch'] not in ('yolo',) else 64,
                           batch=8, rf_trees=10, rf_pixels=20)
            else:
                over = {k: v for k, v in (('epochs', a.epochs), ('patience', a.patience)) if v}
                if a.base and cfg['arch'] in ('unet', 'unetpp', 'cnn'):
                    over['base'] = a.base
                cfg = dict(cfg, **over)
            for seed in a.seeds:
                run_dir = results / g / name / f'seed{seed}'
                if done(run_dir):
                    print(f'[déjà fait] {g}/{name}/seed{seed}'); continue
                print(f'=== {g}/{name}/seed{seed} : {cfg}', flush=True)
                t = time.time()
                try:
                    run_one(cfg, seed, run_dir, a.device)
                    print(f'--- OK en {(time.time() - t) / 60:.1f} min', flush=True)
                except Exception:
                    traceback.print_exc(); failures.append(f'{g}/{name}/seed{seed}')
    print('Échecs :', failures or 'aucun')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
