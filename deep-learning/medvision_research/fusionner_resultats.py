"""Étape 2 : fusionne les archives de la campagne GPU, vérifie le plan d'expériences, lance l'analyse.

    python fusionner_resultats.py medvision_results_etudiant1.zip medvision_results_etudiant2.zip medvision_results_etudiant3.zip
    python fusionner_resultats.py --check-only          # vérifie results/ sans rien extraire
    python fusionner_resultats.py *.zip --no-analyze    # fusion + vérification seulement

1. Fusion : chaque archive (produite par la dernière cellule du notebook de campagne) est extraite dans results/.
   Le préfixe de l'archive est détecté automatiquement ; les dossiers d'analyse locaux (_analysis, _latex) sont ignorés.
   Un run déjà présent et terminé n'est jamais écrasé ; un run terminé remplace un run inachevé. Deux runs terminés
   différents pour le même groupe/config/graine = CONFLIT : on garde l'existant et on le signale (aucun choix sur le test).
2. Vérification du plan (graines du notebook MedVision_GPU_Campaign) : runs manquants, en échec (sans meta.json ou sans
   'summary'), écarts de configuration par rapport à run.py --list (résolution retenue par E1, hyperparamètres d'ARA
   retenus par E4), runs hors plan.
3. Analyse : python analyze.py --results <results> (tableaux, figures, docs/02_livrables/article/results_en.tex).
Rapport : results/_analysis/fusion_report.md et plan_status.csv. Code de sortie 0 si le plan est complet, 1 sinon.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        pass

from mvr import experiments as E          # noqa: E402

# Graines prévues par le notebook de campagne (cellules étudiants 1 à 3). '*' = toutes les configurations du groupe.
SEEDS3 = (42, 43, 44)
PLAN = {
    'E1_resolution': {'*': SEEDS3},
    'E0_references': {'*': (42,)},
    'E3_losses': {'*': (42,)},
    'E2_capacity': {'*': SEEDS3},
    'E2b_optimized': {'*': (42,)},
    'E4_ara_tuning': {'*': (42,)},
    'E5_ablation': {'*': (42,), 'U0_bce_dice': SEEDS3, 'U1_bce_tversky_fixed': SEEDS3, 'ARA_full': SEEDS3},
    'E6_pretrained': {'*': (42,)},
}
RUN_RE = re.compile(r'^(E[^/]+)/([^/]+)/seed(\d+)/')
# Clés propres aux méthodes classiques ou ajoutées par run.py --smoke, sans effet sur les réseaux.
IGNORED_KEYS = {'rf_trees', 'rf_pixels'}


# ------------------------------------------------------------------ fusion
def run_complete(meta_bytes: bytes | None) -> bool:
    if not meta_bytes:
        return False
    try:
        return 'summary' in json.loads(meta_bytes.decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        return False


def read_meta(run_dir: Path) -> dict | None:
    f = run_dir / 'meta.json'
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding='utf-8'))
    except ValueError:
        return None


def archive_members(z: zipfile.ZipFile):
    """Renvoie {chemin relatif à results/: ZipInfo}, préfixe de l'archive retiré, dossiers '_*' et '__MACOSX' exclus."""
    names = [i for i in z.infolist() if not i.is_dir() and '__MACOSX' not in i.filename]
    prefixes = set()
    for i in names:
        parts = PurePosixPath(i.filename.replace('\\', '/')).parts
        if len(parts) >= 4 and parts[-1] == 'meta.json' and parts[-2].startswith('seed') and parts[-4].startswith('E'):
            prefixes.add(parts[:-4])
    if not prefixes:
        raise ValueError("aucun run (E*/<config>/seed*/meta.json) trouvé dans l'archive")
    if len(prefixes) > 1:
        raise ValueError(f'plusieurs racines de résultats dans la même archive : {sorted("/".join(p) or "." for p in prefixes)}')
    prefix = prefixes.pop()
    out = {}
    for i in names:
        parts = PurePosixPath(i.filename.replace('\\', '/')).parts
        if parts[:len(prefix)] != prefix:
            continue
        rel = parts[len(prefix):]
        if not rel or rel[0].startswith('_') or '..' in rel or not rel[0].startswith('E'):
            continue
        out['/'.join(rel)] = i
    return out


def extract(z, info, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with z.open(info) as src, open(dest, 'wb') as dst:
        shutil.copyfileobj(src, dst, 1 << 20)


def merge_archive(path: Path, results: Path, log: dict):
    label = path.name
    with zipfile.ZipFile(path) as z:
        members = archive_members(z)
        runs, loose = defaultdict(dict), {}
        for rel, info in members.items():
            m = RUN_RE.match(rel)
            if m:
                runs[m.group(0).rstrip('/')][rel[m.end():]] = info
            else:
                loose[rel] = info
        for run_rel, files in sorted(runs.items()):
            dest = results / run_rel
            new_meta = z.read(files['meta.json']) if 'meta.json' in files else None
            new_ok = run_complete(new_meta)
            old = read_meta(dest)
            old_ok = bool(old and 'summary' in old)
            if dest.exists() and old_ok:
                if new_ok and json.loads(new_meta.decode('utf-8')).get('summary') == old.get('summary'):
                    log['identical'].append((label, run_rel))
                elif new_ok:
                    log['conflicts'].append((label, run_rel))
                else:
                    log['skipped_incomplete'].append((label, run_rel))
                continue
            if dest.exists() and not new_ok:
                log['skipped_incomplete'].append((label, run_rel))     # deux versions inachevées : on garde l'existante
                continue
            if dest.exists():
                shutil.rmtree(dest)                                     # run terminé qui remplace un run inachevé
                log['replaced'].append((label, run_rel))
            else:
                log['added' if new_ok else 'added_incomplete'].append((label, run_rel))
            for name, info in files.items():
                extract(z, info, dest / name)
        for rel, info in sorted(loose.items()):
            dest = results / rel
            if dest.exists():
                if dest.read_bytes() != z.read(info):
                    log['loose_conflicts'].append((label, rel))
                continue
            extract(z, info, dest)
            log['loose_added'].append((label, rel))
    log['archives'].append((label, len(runs)))


# ------------------------------------------------------------------ vérification du plan
def norm(v):
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def config_diff(expected: dict, got: dict):
    """Compare les seules clés du plan : les méthodes classiques ajoutent à leur config des réglages choisis sur la
    validation (blur, invert, max_depth...), qui ne sont pas des écarts."""
    diffs = []
    for k in sorted(expected):
        if k in IGNORED_KEYS:
            continue
        a, b = norm(expected.get(k)), norm(got.get(k))
        if isinstance(a, float) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9 * max(1.0, abs(a)):
            continue
        if a != b:
            diffs.append(f'{k}: attendu {a}, obtenu {b}')
    return diffs


def check_plan(results: Path):
    groups, R, ara = E.groups(results)
    rows, planned = [], set()
    for g, spec in PLAN.items():
        for name, cfg in groups[g]:
            for seed in spec.get(name, spec['*']):
                run_rel = f'{g}/{name}/seed{seed}'
                planned.add(run_rel)
                d = results / run_rel
                meta = read_meta(d)
                if not d.exists():
                    status, detail = 'manquant', ''
                elif meta is None:
                    status, detail = 'échec', 'meta.json absent (run interrompu ou en erreur)'
                elif 'summary' not in meta:
                    status, detail = 'échec', "meta.json sans 'summary' (évaluation non terminée)"
                else:
                    diffs = config_diff(cfg, meta.get('config', {}))
                    status, detail = ('écart config' if diffs else 'ok'), '; '.join(diffs)
                rows.append({'group': g, 'name': name, 'seed': seed, 'status': status, 'detail': detail,
                             'device': (meta or {}).get('gpu') or (meta or {}).get('device') or '',
                             'epochs_run': (meta or {}).get('epochs_run', ''),
                             'train_min': round(((meta or {}).get('train_time_s') or 0) / 60, 1) if meta else ''})
    extra = []
    for f in sorted(results.glob('E*/*/seed*')):
        rel = '/'.join(f.relative_to(results).parts)
        if f.is_dir() and rel not in planned:
            m = read_meta(f)
            extra.append((rel, 'terminé' if m and 'summary' in m else 'inachevé'))
    return rows, extra, R, ara


# ------------------------------------------------------------------ rapport
def report(rows, extra, R, ara, log, results: Path):
    out = results / '_analysis'; out.mkdir(parents=True, exist_ok=True)
    with open(out / 'plan_status.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cnt = Counter(r['status'] for r in rows)
    L = ['# Fusion des résultats et vérification du plan', '']
    if log['archives']:
        L += ['## Archives fusionnées', ''] + [f'- `{a}` : {n} runs' for a, n in log['archives']] + ['']
        L += [f"Runs ajoutés : {len(log['added'])} terminés, {len(log['added_incomplete'])} inachevés ; "
              f"remplacés (inachevé -> terminé) : {len(log['replaced'])} ; déjà présents identiques : {len(log['identical'])} ; "
              f"versions inachevées ignorées : {len(log['skipped_incomplete'])} ; fichiers annexes ajoutés : {len(log['loose_added'])}.", '']
        if log['conflicts'] or log['loose_conflicts']:
            L += ['### CONFLITS (version existante conservée, à trancher à la main)', '']
            L += [f'- `{r}` (aussi dans `{a}`, résultats différents)' for a, r in log['conflicts'] + log['loose_conflicts']] + ['']
    L += ['## Plan', '', f'Résolution de travail retenue par E1 (validation) : **{R} px**. '
          f"Hyperparamètres d'ARA retenus par E4 (validation) : tau={ara['tau']:g}, K={ara['hn_k']:g}, "
          f"lambda={ara['hn_lambda']:g}, mu={ara['cls_mu']:g}.", '',
          f"**{cnt['ok']}/{len(rows)} runs conformes** ; manquants : {cnt['manquant']} ; en échec : {cnt['échec']} ; "
          f"écarts de configuration : {cnt['écart config']}.", '', '| Groupe | Prévus | OK | Manquants | Échecs | Écarts |',
          '|---|---|---|---|---|---|']
    by_g = defaultdict(Counter)
    for r in rows:
        by_g[r['group']][r['status']] += 1
    for g in PLAN:
        c = by_g[g]
        L.append(f"| {g} | {sum(c.values())} | {c['ok']} | {c['manquant']} | {c['échec']} | {c['écart config']} |")
    for title, st in [('Runs manquants', 'manquant'), ('Runs en échec', 'échec'), ('Écarts de configuration', 'écart config')]:
        sub = [r for r in rows if r['status'] == st]
        if sub:
            L += ['', f'## {title}', '']
            L += [f"- `{r['group']}/{r['name']}/seed{r['seed']}`" + (f" : {r['detail']}" if r['detail'] else '') for r in sub]
    if extra:
        L += ['', '## Runs hors plan (conservés, utilisés par analyze.py s\'ils sont terminés)', '']
        L += [f'- `{r}` ({s})' for r, s in extra]
    dev = Counter(r['device'] for r in rows if r['status'] in ('ok', 'écart config'))
    if dev:
        L += ['', '## Matériel', ''] + [f'- {d or "inconnu"} : {n} runs' for d, n in dev.most_common()]
    missing_cmds = commands_for(rows)
    if missing_cmds:
        L += ['', '## Commandes pour compléter (sur GPU, puis refusionner)', '', '```bash'] + missing_cmds + ['```']
    text = '\n'.join(L) + '\n'
    (out / 'fusion_report.md').write_text(text, encoding='utf-8')
    print(text)
    print(f'Rapport : {out / "fusion_report.md"} | détail : {out / "plan_status.csv"}')
    return cnt['manquant'] + cnt['échec'] == 0


def commands_for(rows):
    """Une commande run.py par groupe et jeu de graines pour les runs manquants ou en échec.
    run.py ne saute que les runs terminés (meta.json avec 'summary') : il relance donc aussi les runs en échec."""
    todo = defaultdict(lambda: defaultdict(set))
    for r in rows:
        if r['status'] in ('manquant', 'échec'):
            todo[r['group']][r['seed']].add(r['name'])
    cmds = []
    for g, by_seed in todo.items():
        by_names = defaultdict(list)
        for seed, names in by_seed.items():
            by_names[tuple(sorted(names))].append(seed)
        for names, seeds in by_names.items():
            cmds.append(f"python run.py --group {g} --seeds {' '.join(map(str, sorted(seeds)))} --only {','.join(names)}")
    return cmds


# ------------------------------------------------------------------ programme
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('archives', nargs='*', type=Path)
    ap.add_argument('--results', type=Path, default=ICI / 'results')
    ap.add_argument('--latex', default=None, help="dossier LaTeX transmis à analyze.py (défaut : docs/02_livrables/article)")
    ap.add_argument('--check-only', action='store_true', help='ne rien extraire, seulement vérifier results/')
    ap.add_argument('--no-analyze', action='store_true', help='ne pas lancer analyze.py')
    a = ap.parse_args()
    if not a.archives and not a.check_only:
        ap.error('donner les archives .zip à fusionner, ou --check-only')
    log = defaultdict(list)
    a.results.mkdir(parents=True, exist_ok=True)
    if not a.check_only:
        for p in a.archives:
            if not p.exists():
                ap.error(f'archive introuvable : {p}')
        for p in a.archives:
            print(f'Fusion de {p} ...', flush=True)
            merge_archive(p, a.results, log)
    rows, extra, R, ara = check_plan(a.results)
    complete = report(rows, extra, R, ara, log, a.results)
    if not a.no_analyze:
        cmd = [sys.executable, str(ICI / 'analyze.py'), '--results', str(a.results)]
        if a.latex:
            cmd += ['--latex', a.latex]
        print('\n$ ' + ' '.join(cmd), flush=True)
        rc = subprocess.call(cmd, cwd=ICI)
        if rc:
            print(f'analyze.py a échoué (code {rc}).')
            sys.exit(rc)
    if log['conflicts'] or log['loose_conflicts']:
        print('ATTENTION : conflits de fusion, voir le rapport.')
    sys.exit(0 if complete and not (log['conflicts'] or log['loose_conflicts']) else 1)


if __name__ == '__main__':
    main()
