"""Prépare le test de charge k6 : importe N images de TEST de BUSI (avec masques de référence) par l'API.

    python jee/e2e/load/prepare_load.py [--n 40]      # puis : docker compose --profile load run --rm k6

Chaque utilisateur virtuel du scénario « predict » segmente son propre examen (une seule segmentation en cours par
examen, sinon 409) : il faut au moins 2 x VUS examens. Les doublons (SHA-256) sont ignorés par le service : le script
peut être relancé sans effet de bord. Variables : GATEWAY_URL, BUSI_DIR (comme e2e_platform.py).
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2e_platform import BUSI, GW, H, PARTITION, token, wait_ready   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=40)
    a = ap.parse_args()
    if not wait_ready():
        sys.exit('Plateforme non prête')
    part = pd.read_csv(PARTITION)
    test = part[part.split == 'test'].iloc[10:10 + a.n]          # les 10 premières servent à e2e_platform.py
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for rid in test.id:
            p = BUSI / rid
            z.write(p, f'Dataset_BUSI_with_GT/{rid}')
            for mp in p.parent.glob(f'{p.stem}_mask*.png'):
                z.write(mp, f'Dataset_BUSI_with_GT/{mp.parent.name}/{mp.name}')
    r = requests.post(f'{GW}/api/data/import', headers=H(token('datascientist1')),
                      files={'archive': ('busi_load.zip', buf.getvalue(), 'application/zip')}, timeout=300)
    rep = r.json() if r.headers.get('content-type', '').startswith('application') else {}
    print(f"import -> {r.status_code} : {rep.get('imported')} importés, {rep.get('skipped')} ignorés")
    total = requests.get(f'{GW}/api/exams', params={'size': 1}, headers=H(token('operateur1'))).json().get('totalElements')
    print(f'examens disponibles : {total}')
    sys.exit(0 if r.status_code in (200, 202) else 1)


if __name__ == '__main__':
    main()
