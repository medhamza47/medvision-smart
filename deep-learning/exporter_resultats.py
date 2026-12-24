"""Copie les résultats du dernier run du notebook vers deep-learning/resultats/ et génère
les macros LaTeX (docs/02_livrables/rapport/resultats_auto.tex) + les figures du rapport et de l'article.

Usage (depuis le dossier deep-learning) :
    python exporter_resultats.py                 # dernier dossier medvision_resultats/standard_*
    python exporter_resultats.py chemin/du/run   # run précis
Relancer ce script après chaque nouvelle exécution du notebook : rapport et article se mettent à jour.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ICI = Path(__file__).resolve().parent
PROJET = ICI.parent
if len(sys.argv) > 1:
    RUN = Path(sys.argv[1]).resolve()
else:
    runs = sorted((ICI / 'medvision_resultats').glob('standard_*')) or sorted((ICI / 'medvision_resultats').glob('*_*'))
    if not runs:
        raise SystemExit('Aucun dossier de résultats : exécuter d\'abord le notebook.')
    RUN = runs[-1]
print('Run utilisé :', RUN)

# ---------------------------------------------------------------- 1. copie stable
DEST = ICI / 'resultats'
if DEST.exists():
    shutil.rmtree(DEST)
DEST.mkdir()
for f in RUN.iterdir():
    if f.suffix in {'.csv', '.json', '.pdf'}:
        shutil.copy2(f, DEST / f.name)
shutil.copytree(RUN / 'figures', DEST / 'figures')
if (RUN / 'export_ai_inference').exists():
    shutil.copytree(RUN / 'export_ai_inference', DEST / 'export_ai_inference')
for f in RUN.glob('*.pt'):
    shutil.copy2(f, DEST / f.name)
(DEST / 'SOURCE_DU_RUN.txt').write_text(str(RUN), encoding='utf-8')

for cible in (PROJET / 'docs' / '02_livrables' / 'rapport' / 'figures',):   # l'article (anglais) utilise les figures d'analyze.py
    cible.mkdir(parents=True, exist_ok=True)
    for png in (RUN / 'figures').glob('*.png'):
        shutil.copy2(png, cible / png.name)

# ---------------------------------------------------------------- 2. lecture
read = lambda name: pd.read_csv(RUN / name, encoding='utf-8-sig')
cfg = json.loads((RUN / 'config.json').read_text(encoding='utf-8'))
comp = read('comparaison_modeles.csv').set_index('Modèle')
classes = read('comparaison_par_classe.csv')
wil = read('tests_wilcoxon.csv')
parts = read('partitions.csv')
sel = read('selection_validation.csv')
tailles = pd.read_csv(RUN / 'erreurs_par_taille.csv', encoding='utf-8-sig', index_col=0)
typo = pd.read_csv(RUN / 'erreurs_typologie.csv', encoding='utf-8-sig', index_col=0)
abl = read('ablation_post_traitement.csv') if (RUN / 'ablation_post_traitement.csv').exists() else None

ORDRE = list(comp.sort_values('Dice', ascending=False).index)
SLUG = {'Otsu': 'Otsu', 'Random Forest': 'RF', 'CNN simple': 'CNN', 'U-Net': 'Unet', 'U-Net++': 'Unetpp', 'YOLO-seg': 'Yolo'}


def f3(x):
    return '--' if pd.isna(x) else f'{x:.3f}'.replace('.', '{,}')


def f1(x):
    return '--' if pd.isna(x) else f'{x:.1f}'.replace('.', '{,}')


def f2(x):
    return '--' if pd.isna(x) else f'{x:.2f}'.replace('.', '{,}')


def tex(s):
    return str(s).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


L = ['% Fichier généré automatiquement par deep-learning/exporter_resultats.py — ne pas modifier à la main.',
     f'% Source : {RUN.name}']
mac = lambda name, val: L.append(f'\\newcommand{{\\{name}}}{{{val}}}')

mac('resProfil', cfg['profil'])
mac('resTaille', cfg['size'])
mac('resGraine', cfg['seed'])
mac('resNbImages', cfg['images_conservees'])
mac('resNbGroupes', cfg['groupes'])
mac('resEpoquesMax', cfg['final_epochs'])
mac('resPatience', cfg['patience'])
mac('resTorch', cfg['torch'].split('+')[0])
mac('resRetenu', cfg['modele_retenu_validation'])
mac('resMeilleurTest', ORDRE[0])
for split in ('train', 'val', 'test'):
    mac('resN' + split.capitalize(), int((parts.split == split).sum()))
mac('resNTestLesion', int(((parts.split == 'test') & (parts.classe != 'normal')).sum()))
mac('resNTestNormal', int(((parts.split == 'test') & (parts.classe == 'normal')).sum()))

for model, slug in SLUG.items():
    r = comp.loc[model]
    mac(f'resDice{slug}', f3(r['Dice']))
    mac(f'resIoU{slug}', f3(r['IoU']))
    mac(f'resRappel{slug}', f3(r['Rappel']))
    mac(f'resPrecision{slug}', f3(r['Précision']))
    mac(f'resMapCinq{slug}', f3(r['mAP50']))
    mac(f'resLat{slug}', f1(r['Inférence (ms/image)']))
    mac(f'resTrain{slug}', f1(r['Entraînement (s)']))
    mac(f'resFA{slug}', f1(r['Fausses alarmes images normales (%)']))
    mac(f'resParams{slug}', f2(r['Paramètres (M)']))
    mac(f'resICBas{slug}', f3(r['Dice IC95 bas']))
    mac(f'resICHaut{slug}', f3(r['Dice IC95 haut']))
    mac(f'resDiceVal{slug}', f3(r['Dice validation']))
for _, w in wil.iterrows():
    p = w['p-valeur']
    mac(f"resP{SLUG[w['B']]}", ('<0{,}001' if p < 1e-3 else f3(p)))
    mac(f"resGagne{SLUG[w['B']]}", f1(w['A gagne (% images)']))
for model in ('U-Net', 'U-Net++'):
    sub = classes[(classes['Modèle'] == model)].set_index('Classe')
    mac(f'resDiceBenin{SLUG[model]}', f3(sub.loc['benign', 'Dice']))
    mac(f'resDiceMalin{SLUG[model]}', f3(sub.loc['malignant', 'Dice']))
    for k, col in enumerate(tailles.columns):
        mac(f"resTaille{['Petites', 'Moyennes', 'Grandes'][k]}{SLUG[model]}", f3(tailles.loc[model, col]))
    mac(f'resManquees{SLUG[model]}', int(typo.loc[model, 'Lésions manquées (Rappel<0.1)']))

# -------- tableaux
def tableau(nom, entetes, lignes, align):
    L.append(f'\\newcommand{{\\{nom}}}{{%')
    L.append(f'\\begin{{tabular}}{{{align}}}\\toprule')
    L.append(' & '.join(entetes) + r' \\ \midrule')
    for ln in lignes:
        L.append(' & '.join(ln) + r' \\')
    L.append(r'\bottomrule\end{tabular}}')

tableau('tabComparaison',
        ['Méthode', 'Dice', 'IC95\\,\\%', 'IoU', 'Préc.', 'Rappel', 'mAP@50', 'mAP@50:95'],
        [[tex(m) + (' $\\star$' if m == cfg['modele_retenu_validation'] else ''), f3(r['Dice']),
          f"[{f3(r['Dice IC95 bas'])} ; {f3(r['Dice IC95 haut'])}]", f3(r['IoU']), f3(r['Précision']),
          f3(r['Rappel']), f3(r['mAP50']), f3(r['mAP50-95'])] for m, r in comp.loc[ORDRE].iterrows()],
        'lccccccc')
tableau('tabCouts',
        ['Méthode', 'Réglage (s)', 'Entraîn. (s)', 'Inférence (ms/img)', 'Param. (M)', 'Fausses alarmes (\\%)'],
        [[tex(m), f1(r['Réglage (s)']), f1(r['Entraînement (s)']), f1(r['Inférence (ms/image)']),
          f2(r['Paramètres (M)']), f1(r['Fausses alarmes images normales (%)'])] for m, r in comp.loc[ORDRE].iterrows()],
        'lccccc')
tableau('tabWilcoxon',
        ['U-Net++ contre', 'Dice A', 'Dice B', 'Écart', '$p$', 'Significatif'],
        [[tex(w['B']), f3(w['Dice A']), f3(w['Dice B']), f3(w['Écart moyen']),
          ('$<0{,}001$' if w['p-valeur'] < 1e-3 else f3(w['p-valeur'])), 'oui' if w['Significatif (5 %)'] else 'non']
         for _, w in wil.iterrows()], 'lccccc')
pc = (parts.groupby(['split', 'classe']).size().unstack(fill_value=0).reindex(['train', 'val', 'test']))
tableau('tabPartitions', ['Partition', 'Bénigne', 'Maligne', 'Normale', 'Total'],
        [[{'train': 'Entraînement', 'val': 'Validation', 'test': 'Test'}[s], *[str(int(pc.loc[s, c])) for c in ['benign', 'malignant', 'normal']], str(int(pc.loc[s].sum()))] for s in pc.index],
        'lcccc')
tableau('tabTailles', ['Méthode', *[tex(c) for c in tailles.columns]],
        [[tex(m), *[f3(v) for v in tailles.loc[m]]] for m in ORDRE], 'lccc')
tableau('tabClasses', ['Méthode', 'Dice bénigne', 'Dice maligne', 'Rappel bénigne', 'Rappel maligne'],
        [[tex(m), *[f3(classes[(classes['Modèle'] == m) & (classes.Classe == c)][k].iloc[0])
                    for k in ('Dice', 'Rappel') for c in ('benign', 'malignant')]] for m in ORDRE], 'lcccc')
hp = []
for _, s in sel.iterrows():
    h = json.loads(s['Hyperparamètres retenus'])
    hp.append([tex(s['Modèle']), tex(', '.join(f'{k}={v}' for k, v in h.items())), f3(s['Dice validation'])])
tableau('tabHyper', ['Méthode', 'Hyperparamètres retenus (validation)', 'Dice val.'], hp, 'lp{8.2cm}c')
if abl is not None:
    tableau('tabAblationNotebook', ['Modèle', 'Variante', 'Dice lésions', 'Rappel', 'Dice toutes images', 'Fausses alarmes (\\%)'],
            [[tex(r['Modèle']), tex(r['Variante']), f3(r['Dice lésions']), f3(r['Rappel lésions']),
              f3(r['Dice toutes images']), f1(r['Fausses alarmes normales (%)'])] for _, r in abl.iterrows()], 'llcccc')
    for model in ('U-Net', 'U-Net++'):
        sub = abl[abl['Modèle'] == model]
        mac(f'resFAPost{SLUG[model]}', f1(sub.iloc[1]['Fausses alarmes normales (%)']))
        mac(f'resDicePost{SLUG[model]}', f3(sub.iloc[1]['Dice lésions']))
        mac(f'resVariantePost{SLUG[model]}', tex(sub.iloc[1]['Variante']))
        mac(f'resDiceAllAvant{SLUG[model]}', f3(sub.iloc[0]['Dice toutes images']))
        mac(f'resDiceAllApres{SLUG[model]}', f3(sub.iloc[1]['Dice toutes images']))
else:
    L.append(r'\newcommand{\tabAblationNotebook}{(ablation non disponible)}')

for dossier in ('rapport',):
    sortie = PROJET / 'docs' / '02_livrables' / dossier / 'resultats_auto.tex'
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('Macros LaTeX :', sortie)
print('Résultats copiés dans :', DEST)
