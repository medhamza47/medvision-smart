"""Exécute la file d'expériences de l'article avec N processus parallèles.

    python lancer.py                 # toute la file (les runs déjà terminés sont sautés)
    python lancer.py --workers 3 --threads 5
Les journaux sont dans runs/logs/. Relançable à tout moment.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ICI = Path(__file__).resolve().parent
# Ordre = priorité (les plus utiles à l'article d'abord).
FILE = (
    ['otsu'] +
    [f'unetpp_s{s}' for s in (42, 43, 44, 45, 46)] +
    [f'unet_s{s}' for s in (42, 43, 44, 45, 46)] +
    [f'unetmatch_s{s}' for s in (42, 43, 44)] +
    [f'yolopre_s{s}' for s in (42, 43, 44)] +
    [f'yolo_s{s}' for s in (42, 43, 44)] +
    [f'cnn_s{s}' for s in (42, 43, 44)] +
    [f'rf_s{s}' for s in (42, 43, 44)] +
    ['smpunet_r18pre_s42', 'smpunet_r18scratch_s42', 'smpunetpp_r18pre_s42'] +
    ['unet256_s42', 'unetpp256_s42']
)


def run(job, threads):
    if (ICI / 'runs' / f'{job}.npz').exists():
        return job, 'déjà fait'
    env = dict(os.environ, THREADS=str(threads), PYTHONIOENCODING='utf-8')
    t = time.time()
    with open(ICI / 'runs' / 'logs' / f'{job}.stdout', 'w', encoding='utf-8') as out:
        code = subprocess.call([sys.executable, 'run.py', job], cwd=ICI, env=env, stdout=out, stderr=subprocess.STDOUT)
    status = 'OK' if code == 0 else f'ÉCHEC ({code})'
    print(f'{time.strftime("%H:%M:%S")} {job:24s} {status} en {(time.time() - t) / 60:.1f} min', flush=True)
    return job, status


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--threads', type=int, default=5)
    ap.add_argument('jobs', nargs='*')
    a = ap.parse_args()
    (ICI / 'runs' / 'logs').mkdir(parents=True, exist_ok=True)
    jobs = a.jobs or FILE
    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(lambda j: run(j, a.threads), jobs))
    failed = [j for j, s in results if s.startswith('ÉCHEC')]
    print('Terminé. Échecs :', failed or 'aucun')
