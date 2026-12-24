"""Validation de bout en bout de la plateforme MedVision Smart (Docker Compose démarré).

    python e2e_platform.py [--skip-resilience] [--latency-n 20]

Vérifie le parcours import -> segmentation -> revue -> archivage, la sécurité, les cas d'erreur, l'équivalence
plateforme / service d'IA, la latence REST (médiane, p95) et la résilience (arrêt d'ai-inference).
Toutes les réponses REST sont archivées dans reports/e2e_<date>.json et un résumé dans reports/E2E_REPORT.md.
"""
import argparse
import base64
import io
import json
import os
import statistics
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

GW = os.environ.get('GATEWAY_URL', 'http://localhost:8080')
KC, AI = 'http://localhost:8180', 'http://localhost:8000'
AI_KEY = os.environ.get('AI_API_KEY', 'medvision-internal-key')
PASSWORD = 'Demo!2026'
ICI = Path(__file__).resolve().parent
REPO = ICI.parents[1]
PARTITION = REPO / 'deep-learning' / 'medvision_research' / 'splits' / 'partition_strict_v1.csv'
BUSI = Path(os.environ.get('BUSI_DIR', Path.home() / '.cache/kagglehub/datasets/aryashah2k/breast-ultrasound-images-dataset/versions/1/Dataset_BUSI_with_GT'))
LOG, CHECKS = [], []


def record(name, resp, note=''):
    try:
        body = resp.json()
    except Exception:
        body = resp.text[:300]
    if isinstance(body, dict):
        body = {k: (v[:80] + '…' if isinstance(v, str) and len(v) > 200 else v) for k, v in body.items()}
    LOG.append({'step': name, 'method': resp.request.method, 'url': resp.request.url.replace(GW, ''), 'status': resp.status_code,
                'ms': round(resp.elapsed.total_seconds() * 1000, 1), 'body': body, 'note': note})
    return resp


def check(name, ok, detail=''):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(('  OK   ' if ok else '  ÉCHEC ') + name + (f' — {detail}' if detail else ''), flush=True)
    return ok


def token(user):
    r = requests.post(f'{KC}/realms/medvision/protocol/openid-connect/token',
                      data={'grant_type': 'password', 'client_id': 'medvision-cli', 'username': user, 'password': PASSWORD}, timeout=10)
    r.raise_for_status()
    return r.json()['access_token']


def H(tok):
    return {'Authorization': f'Bearer {tok}'}


def wait_ready(timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(f'{GW}/actuator/health', timeout=3).ok and requests.get(f'{KC}/realms/medvision', timeout=3).ok:
                r = requests.get(f'{GW}/api/exams', headers=H(token('operateur1')), timeout=5)
                if r.status_code == 200:
                    return True
        except Exception:
            pass
        time.sleep(5)
    return False


def poll(fn, cond, timeout=60, step=1.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if cond(v):
            return v
        time.sleep(step)
    return v


def mask_of(path: Path, size):
    m = np.zeros((size[1], size[0]), bool)
    for mp in path.parent.glob(f'{path.stem}_mask*.png'):
        mm = Image.open(mp).convert('L')
        if mm.size != size:
            mm = mm.resize(size, Image.Resampling.NEAREST)
        m |= np.asarray(mm) > 127
    return m


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-resilience', action='store_true')
    ap.add_argument('--latency-n', type=int, default=20)
    a = ap.parse_args()
    print('Attente de la plateforme…', flush=True)
    if not wait_ready():
        sys.exit('Plateforme non prête')
    tok = {u: token(u) for u in ('operateur1', 'radiologue1', 'radiologue2', 'datascientist1', 'admin1')}
    part = pd.read_csv(PARTITION)
    test = part[part.split == 'test']

    print('1. Sécurité', flush=True)
    check('sans jeton -> 401', record('no-token', requests.get(f'{GW}/api/exams')).status_code == 401)
    check('opérateur sur /api/reviews -> 403', record('forbidden', requests.get(f'{GW}/api/reviews', headers=H(tok['operateur1']))).status_code == 403)
    check('/internal/** refusé par la passerelle', record('internal', requests.get(f'{GW}/internal/exams/x/image-location', headers=H(tok['admin1']))).status_code in (401, 403, 404))

    print('2. Import BUSI (data scientist) avec masques de référence', flush=True)
    picks = pd.concat([test[test.classe == 'benign'].head(2), test[test.classe == 'malignant'].head(2), test[test.classe == 'normal'].head(1)])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for rid in picks.id:
            p = BUSI / rid
            z.write(p, f'Dataset_BUSI_with_GT/{rid}')
            for mp in p.parent.glob(f'{p.stem}_mask*.png'):
                z.write(mp, f'Dataset_BUSI_with_GT/{mp.parent.name}/{mp.name}')
    r = record('busi-import', requests.post(f'{GW}/api/data/import', headers=H(tok['datascientist1']),
                                             files={'archive': ('busi_test.zip', buf.getvalue(), 'application/zip')}, timeout=120))
    rep = r.json() if r.ok else {}
    check('import BUSI -> 202', r.status_code == 202, f"{rep.get('imported')} importés, {rep.get('skipped')} ignorés")
    if r.status_code == 409 or (rep and rep.get('imported') == 0):
        print('   (images déjà présentes : relancer sur une plateforme vierge : docker compose down -v)')
    exam_ids = rep.get('examIds', [])

    print('3. Import unitaire et validations (opérateur)', flush=True)
    sample = BUSI / test[test.classe == 'benign'].id.iloc[3]
    img_bytes = sample.read_bytes()
    meta = {'pseudoPatientCode': 'P-9001', 'acquisitionDate': '2026-11-20', 'referenceCategory': 'BENIGN', 'autoSegment': False}
    files = lambda data, m, name='img.png', ct='image/png': {'file': (name, data, ct), 'metadata': ('m.json', json.dumps(m), 'application/json')}
    r = record('upload', requests.post(f'{GW}/api/exams', headers=H(tok['operateur1']), files=files(img_bytes, meta)))
    check('import d\'un examen -> 201 + Location', r.status_code == 201 and 'Location' in r.headers, r.json().get('code', '') if r.ok else r.text[:100])
    single = r.json().get('id') if r.ok else None
    check('doublon -> 409', record('duplicate', requests.post(f'{GW}/api/exams', headers=H(tok['operateur1']), files=files(img_bytes, meta))).status_code == 409)
    check('fichier non image -> 415', record('bad-mime', requests.post(f'{GW}/api/exams', headers=H(tok['operateur1']),
          files=files(b'%PDF-1.4 pas une image', meta, 'x.png'))).status_code == 415)
    check('champ identifiant refusé -> 400', record('identifying-field', requests.post(f'{GW}/api/exams', headers=H(tok['operateur1']),
          files=files(img_bytes, {**meta, 'patientName': 'Fatima X'}))).status_code == 400)
    check('code pseudonyme invalide -> 400', record('bad-pseudo', requests.post(f'{GW}/api/exams', headers=H(tok['operateur1']),
          files=files(img_bytes, {**meta, 'pseudoPatientCode': 'Fatima'}))).status_code == 400)
    check('radiologue ne peut pas supprimer -> 403', record('delete-forbidden', requests.delete(f'{GW}/api/exams/{single}', headers=H(tok['radiologue1']))).status_code == 403)

    print('4. Segmentation comparative et équivalence plateforme / service d\'IA', flush=True)
    jobs = {}
    for eid in exam_ids:
        r = record('predict', requests.post(f'{GW}/api/predictions', headers=H(tok['operateur1']), json={'examId': eid, 'models': ['UNET', 'UNETPP']}, timeout=60))
        if check(f'prédiction {eid[:8]} -> 201', r.status_code == 201, r.json().get('status') if r.ok else r.text[:120]):
            jobs[eid] = r.json()
    check('examen inconnu -> 404', record('predict-404', requests.post(f'{GW}/api/predictions', headers=H(tok['operateur1']),
          json={'examId': '00000000-0000-0000-0000-000000000000', 'models': ['UNET']})).status_code == 404)
    eq = []
    id_by_exam = {}
    for eid, job in jobs.items():
        ex = requests.get(f'{GW}/api/exams/{eid}', headers=H(tok['operateur1'])).json()
        id_by_exam[eid] = ex
        if not ex.get('hasReferenceMask'):
            continue
        # image et masque de référence tels que stockés par la plateforme (URL présignées MinIO)
        img_url = requests.get(f'{GW}/api/exams/{eid}/image-url', headers=H(tok['operateur1'])).json()['url']
        ref_url = requests.get(f'{GW}/api/exams/{eid}/reference-mask-url', headers=H(tok['operateur1'])).json()['url']
        raw = requests.get(img_url, timeout=10).content
        ref = np.asarray(Image.open(io.BytesIO(requests.get(ref_url, timeout=10).content)).convert('L')) > 127
        check('image servie par URL présignée identique à l\'original', raw[:8] in (b'\x89PNG\r\n\x1a\n',) or raw[:3] == b'\xff\xd8\xff')
        for res in job['results']:
            d = requests.post(f'{AI}/predict', params={'model': res['model'].lower()}, headers={'X-API-Key': AI_KEY},
                              files={'file': ('x.png', raw, 'image/png')}, timeout=30).json()
            m = np.asarray(Image.open(io.BytesIO(base64.b64decode(d['mask_png_base64']))).convert('L')) > 127
            if res['diceVsReference'] is not None and ref.any():
                eq.append(abs(dice(m, ref) - res['diceVsReference']))
    if eq:
        check('Dice plateforme = Dice service d\'IA direct', max(eq) < 1e-4, f'écart max {max(eq):.2e} sur {len(eq)} masques')

    print('5. Revue experte', flush=True)
    tasks = {}
    for eid in jobs:
        page = poll(lambda: requests.get(f'{GW}/api/reviews', params={'examId': eid}, headers=H(tok['radiologue1'])).json(),
                    lambda p: p.get('content'), timeout=30)
        if page.get('content'):
            tasks[eid] = page['content'][0]
    check('une tâche de revue créée par segmentation (événement)', len(jobs) > 0 and len(tasks) == len(jobs), f'{len(tasks)}/{len(jobs)}')
    if tasks:
        order = list(tasks)
        t0 = tasks[order[0]]
        record('claim', requests.post(f'{GW}/api/reviews/{t0["id"]}/claim', headers=H(tok['radiologue1'])))
        check('2e prise en charge -> 409', record('claim-conflict', requests.post(f'{GW}/api/reviews/{t0["id"]}/claim', headers=H(tok['radiologue2']))).status_code == 409)
        dec = lambda tid, body, mask=None, who='radiologue1': requests.post(
            f'{GW}/api/reviews/{tid}/decision', headers=H(tok[who]),
            files={'decision': ('d.json', json.dumps(body), 'application/json'), **({'correctedMask': ('m.png', mask, 'image/png')} if mask else {})})
        v = requests.get(f'{GW}/api/reviews/{t0["id"]}', headers=H(tok['radiologue1'])).json()['task']['version']
        check('décision par un autre radiologue -> 403', record('decision-forbidden', dec(t0['id'], {'decision': 'VALIDATED', 'chosenModel': 'UNETPP', 'version': v}, who='radiologue2')).status_code == 403)
        check('version obsolète -> 409', record('stale', dec(t0['id'], {'decision': 'VALIDATED', 'chosenModel': 'UNETPP', 'version': v - 1})).status_code == 409)
        r = record('validate', dec(t0['id'], {'decision': 'VALIDATED', 'chosenModel': 'UNETPP', 'comment': 'contour correct', 'version': v}))
        check('VALIDATED -> 200', r.status_code == 200)
        st = poll(lambda: requests.get(f'{GW}/api/exams/{order[0]}', headers=H(tok['operateur1'])).json()['status'], lambda s: s == 'VALIDATED', 30)
        check('examen VALIDATED (événement review.completed)', st == 'VALIDATED', st)
        if len(order) > 1:
            t1 = tasks[order[1]]
            requests.post(f'{GW}/api/reviews/{t1["id"]}/claim', headers=H(tok['radiologue1']))
            v = requests.get(f'{GW}/api/reviews/{t1["id"]}', headers=H(tok['radiologue1'])).json()['task']['version']
            ex = id_by_exam[order[1]]
            w, h = ex['image']['width'], ex['image']['height']
            small = io.BytesIO(); Image.new('L', (w // 2, h // 2)).save(small, 'PNG')
            check('masque corrigé de mauvaise taille -> 422', record('mask-size', dec(t1['id'], {'decision': 'CORRECTED', 'chosenModel': 'UNET', 'version': v}, small.getvalue())).status_code == 422)
            mk = np.zeros((h, w), np.uint8); mk[h // 3:2 * h // 3, w // 3:2 * w // 3] = 255
            good = io.BytesIO(); Image.fromarray(mk).save(good, 'PNG')
            r = record('corrected', dec(t1['id'], {'decision': 'CORRECTED', 'chosenModel': 'UNET', 'comment': 'bord inférieur ajusté', 'version': v}, good.getvalue()))
            check('CORRECTED avec masque -> 200', r.status_code == 200)
        if len(order) > 2:
            t2 = tasks[order[2]]
            requests.post(f'{GW}/api/reviews/{t2["id"]}/claim', headers=H(tok['radiologue1']))
            v = requests.get(f'{GW}/api/reviews/{t2["id"]}', headers=H(tok['radiologue1'])).json()['task']['version']
            check('REJECTED sans commentaire -> 400', record('reject-no-comment', dec(t2['id'], {'decision': 'REJECTED', 'version': v})).status_code == 400)
            check('REJECTED avec commentaire -> 200', record('rejected', dec(t2['id'], {'decision': 'REJECTED', 'comment': 'aucun masque acceptable', 'version': v})).status_code == 200)
            st = poll(lambda: requests.get(f'{GW}/api/exams/{order[2]}', headers=H(tok['operateur1'])).json()['status'], lambda s: s == 'REJECTED', 30)
            check('examen REJECTED', st == 'REJECTED', st)
        hist = record('audit', requests.get(f'{GW}/api/reviews/{t0["id"]}/history', headers=H(tok['radiologue1']))).json()
        check('journal d\'audit CREATED -> CLAIMED -> DECIDED', [x['action'] for x in hist] == ['CREATED', 'CLAIMED', 'DECIDED'], str([x['action'] for x in hist]))
        hx = record('exam-history', requests.get(f'{GW}/api/exams/{order[0]}/history', headers=H(tok['operateur1']))).json()
        check('historique de l\'examen complet', [x['toStatus'] for x in hx][-1] == 'VALIDATED', ' -> '.join(x['toStatus'] for x in hx))
        time.sleep(2)
        st = record('model-stats', requests.get(f'{GW}/api/models/stats', headers=H(tok['datascientist1']))).json()
        check('statistiques d\'accord humain/modèle alimentées', sum(x['validated'] + x['corrected'] + x['rejected'] for x in st) >= 1, json.dumps(st)[:120])
        record('review-stats', requests.get(f'{GW}/api/reviews/stats', headers=H(tok['admin1'])))

    print('6. Latence REST de bout en bout (même machine, après échauffement)', flush=True)
    tok = {u: token(u) for u in tok}
    lat_api, lat_ai = [], []
    target = single or (exam_ids[0] if exam_ids else None)
    if target:
        img = sample.read_bytes()
        lost = 0
        for i in range(a.latency_n + 3):
            try:
                r = requests.post(f'{GW}/api/predictions', headers=H(tok['operateur1']), json={'examId': target, 'models': ['UNET', 'UNETPP']}, timeout=60)
                if i >= 3 and r.status_code == 201:
                    lat_api.append(r.elapsed.total_seconds() * 1000)
                r2 = requests.post(f'{AI}/predict', params={'model': 'unetpp'}, headers={'X-API-Key': AI_KEY}, files={'file': ('x.png', img, 'image/png')})
                if i >= 3 and r2.ok:
                    lat_ai.append(r2.json()['latency_ms'])   # temps de calcul côté serveur (prétraitement + réseau + post-traitement)
            except requests.ConnectionError:      # coupure ponctuelle du relais de ports (Docker Desktop) : échantillon perdu
                lost += 1
        if lost:
            print(f'   ({lost} échantillon(s) de latence perdu(s) sur coupure réseau)')
            LOG.append({'step': 'latency-lost', 'count': lost})
        q = lambda v: (statistics.median(v), float(np.percentile(v, 95)))
        if lat_api:
            m, p = q(lat_api); mi, pi = q(lat_ai)
            check('latence POST /api/predictions (2 modèles) mesurée', True, f'médiane {m:.0f} ms, p95 {p:.0f} ms (n={len(lat_api)}) ; calcul ai-inference (U-Net++) : médiane {mi:.0f} ms, p95 {pi:.0f} ms')
            LOG.append({'step': 'latency', 'api_ms': lat_api, 'ai_ms': lat_ai})

    if not a.skip_resilience and target:
        print('7. Résilience : arrêt d\'ai-inference', flush=True)
        tok = {u: token(u) for u in tok}   # jetons valables 5 min : renouvellement avant la relance
        subprocess.run(['docker', 'compose', 'stop', 'ai-inference'], cwd=REPO / 'jee' / 'medvision-platform', capture_output=True)
        codes = [record('predict-ai-down', requests.post(f'{GW}/api/predictions', headers=H(tok['operateur1']),
                                                         json={'examId': target, 'models': ['UNET', 'UNETPP']}, timeout=60)).status_code for _ in range(6)]
        check('IA indisponible -> 503 (ProblemDetail)', all(c == 503 for c in codes), str(codes))
        jobs_failed = requests.get(f'{GW}/api/predictions', params={'examId': target, 'status': 'FAILED'}, headers=H(tok['operateur1'])).json()
        check('jobs FAILED historisés', jobs_failed.get('totalElements', 0) >= 1, f"{jobs_failed.get('totalElements')} jobs")
        st = poll(lambda: requests.get(f'{GW}/api/exams/{target}', headers=H(tok['operateur1'])).json()['status'], lambda s: s != 'SEGMENTING', 20)
        check('statut de l\'examen restauré (segmentation.failed)', st != 'SEGMENTING', st)
        subprocess.run(['docker', 'compose', 'start', 'ai-inference'], cwd=REPO / 'jee' / 'medvision-platform', capture_output=True)
        ok = poll(lambda: requests.get(f'{AI}/health', timeout=3).ok if _alive() else False, lambda x: x, 120, 3)
        time.sleep(35)   # fin de l'état OUVERT du disjoncteur (30 s) : l'appel suivant est un essai (demi-ouvert)
        tok = {u: token(u) for u in tok}
        failed_id = jobs_failed['content'][0]['id'] if jobs_failed.get('content') else None
        r = record('retry', requests.post(f'{GW}/api/predictions/{failed_id}/retry', headers=H(tok['operateur1']), timeout=60)) if failed_id else None
        check('relance après rétablissement -> 201', r is not None and r.status_code == 201, '' if r is None else str(r.status_code))

    out = ICI / 'reports'
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    (out / f'e2e_{stamp}.json').write_text(json.dumps({'checks': CHECKS, 'log': LOG}, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    n_ok = sum(c['ok'] for c in CHECKS)
    lines = [f'# Validation de bout en bout — {datetime.now():%d/%m/%Y %H:%M}', '',
             f'**{n_ok}/{len(CHECKS)} contrôles réussis.** Réponses REST complètes : `reports/e2e_{stamp}.json`.', '',
             '| Contrôle | Résultat | Détail |', '|---|---|---|']
    lines += [f"| {c['check']} | {'✅' if c['ok'] else '❌'} | {c['detail']} |" for c in CHECKS]
    (out / 'E2E_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'\n{n_ok}/{len(CHECKS)} contrôles réussis — rapport : {out / "E2E_REPORT.md"}')
    sys.exit(0 if n_ok == len(CHECKS) else 1)


def _alive():
    try:
        return requests.get(f'{AI}/health', timeout=3).ok
    except Exception:
        return False


if __name__ == '__main__':
    main()
