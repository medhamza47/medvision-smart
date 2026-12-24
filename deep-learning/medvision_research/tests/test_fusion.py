"""Tests de fusionner_resultats.py (étape 2), sans BUSI ni GPU : archives synthétiques.
Exécution : python tests/test_fusion.py   (ou pytest)."""
import json
import shutil
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fusionner_resultats as F           # noqa: E402
from mvr import experiments as E          # noqa: E402


def meta(cfg, dice=0.8, done=True):
    m = {'config': cfg, 'seed': 42, 'device': 'cuda', 'gpu': 'Tesla T4', 'epochs_run': 40, 'train_time_s': 600}
    if done:
        m['summary'] = {'post': {'Dice': dice}}
    return json.dumps(m)


def make_zip(path, runs, prefix='', extra=()):
    with zipfile.ZipFile(path, 'w') as z:
        for rel, content in runs.items():
            z.writestr(f'{prefix}{rel}/meta.json', content)
            z.writestr(f'{prefix}{rel}/history.csv', 'epoch\n1\n')
        for rel, content in extra:
            z.writestr(f'{prefix}{rel}', content)


def plan_cfg(results, group, name):
    return dict(E.groups(results)[0][group])[name]


def test_merge_conflicts_and_replacement():
    tmp = Path(tempfile.mkdtemp())
    try:
        res = tmp / 'results'
        c_otsu = plan_cfg(res, 'E0_references', 'otsu')
        c_bce = plan_cfg(res, 'E3_losses', 'bce')
        c_tau = plan_cfg(res, 'E4_ara_tuning', 'A_tau0.1')
        make_zip(tmp / 'a.zip', {'E0_references/otsu/seed42': meta(dict(c_otsu, blur=3)),       # réglage val. ajouté
                                 'E3_losses/bce/seed42': meta(c_bce),
                                 'E4_ara_tuning/A_tau0.1/seed42': meta(c_tau, done=False)},
                 extra=[('_analysis/all_runs.csv', 'x'), ('E0_data/vanishing_lesions.csv', 'size\n64\n')])
        make_zip(tmp / 'b.zip', {'E3_losses/bce/seed42': meta(c_bce),                             # doublon identique
                                 'E4_ara_tuning/A_tau0.1/seed42': meta(c_tau)},                   # inachevé -> terminé
                 prefix='results/', extra=[('_latex/results_en.tex', '%')])
        make_zip(tmp / 'c.zip', {'E3_losses/bce/seed42': meta(c_bce, dice=0.1)},                  # conflit
                 prefix='medvision_results_etudiant3/')
        log = defaultdict(list)
        for p in ('a.zip', 'b.zip', 'c.zip'):
            F.merge_archive(tmp / p, res, log)
        assert not (res / '_analysis').exists() and not (res / '_latex').exists()
        assert (res / 'E0_data' / 'vanishing_lesions.csv').exists()
        assert [r for _, r in log['identical']] == ['E3_losses/bce/seed42']
        assert [r for _, r in log['replaced']] == ['E4_ara_tuning/A_tau0.1/seed42']
        assert [r for _, r in log['conflicts']] == ['E3_losses/bce/seed42']
        kept = json.loads((res / 'E3_losses/bce/seed42/meta.json').read_text(encoding='utf-8'))
        assert kept['summary']['post']['Dice'] == 0.8                                            # l'existant est gardé
        rows, extra, R, ara = F.check_plan(res)
        st = {(r['group'], r['name'], r['seed']): r['status'] for r in rows}
        assert len(rows) == 72 and R == 256
        assert st[('E0_references', 'otsu', 42)] == 'ok'                                         # blur n'est pas un écart
        assert st[('E3_losses', 'bce', 42)] == 'ok' and st[('E4_ara_tuning', 'A_tau0.1', 42)] == 'ok'
        assert st[('E5_ablation', 'ARA_full', 44)] == 'manquant'
        assert sum(s == 'manquant' for s in st.values()) == 69
        cmds = F.commands_for(rows)
        assert 'python run.py --group E5_ablation --seeds 43 44 --only ARA_full,U0_bce_dice,U1_bce_tversky_fixed' in cmds
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_failed_and_config_mismatch():
    tmp = Path(tempfile.mkdtemp())
    try:
        res = tmp / 'results'
        c = plan_cfg(res, 'E2_capacity', 'unetpp_b32')
        (res / 'E2_capacity/unetpp_b32/seed42').mkdir(parents=True)
        (res / 'E2_capacity/unetpp_b32/seed42/meta.json').write_text(meta(dict(c, size=128)), encoding='utf-8')
        (res / 'E2_capacity/unetpp_b32/seed43').mkdir(parents=True)                               # interrompu
        (res / 'E2_capacity/unetpp_b32/seed44').mkdir(parents=True)
        (res / 'E2_capacity/unetpp_b32/seed44/meta.json').write_text(meta(c, done=False), encoding='utf-8')
        (res / 'E2_capacity/unetpp_b32/seed45').mkdir(parents=True)                               # hors plan
        rows, extra, R, ara = F.check_plan(res)
        st = {r['seed']: r for r in rows if r['group'] == 'E2_capacity' and r['name'] == 'unetpp_b32'}
        assert st[42]['status'] == 'écart config' and 'size: attendu 256, obtenu 128' in st[42]['detail']
        assert st[43]['status'] == 'échec' and st[44]['status'] == 'échec'
        assert extra == [('E2_capacity/unetpp_b32/seed45', 'inachevé')]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_rejects_archive_without_runs():
    tmp = Path(tempfile.mkdtemp())
    try:
        with zipfile.ZipFile(tmp / 'vide.zip', 'w') as z:
            z.writestr('notes.txt', 'rien')
        try:
            F.merge_archive(tmp / 'vide.zip', tmp / 'results', defaultdict(list))
            raise AssertionError('archive sans run acceptée')
        except ValueError:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('OK', name)
