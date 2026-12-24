"""Prépare medvision_research.zip à téléverser comme « Dataset » Kaggle (Add Data > Upload).

    python make_kaggle_bundle.py
Le notebook de campagne trouve alors /kaggle/input/<nom>/medvision_research sans passer par GitHub.
Sont exclus : caches, résultats, journaux.
"""
import zipfile
from pathlib import Path

ICI = Path(__file__).resolve().parent
EXCLUDE = {'cache', 'results', 'results_cv', 'results_smoke', '__pycache__', '.ipynb_checkpoints'}

out = ICI.parent / 'medvision_research.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(ICI.rglob('*')):
        rel = f.relative_to(ICI)
        if f.is_dir() or EXCLUDE & set(rel.parts) or f.suffix in {'.log', '.err', '.zip', '.pt'}:
            continue
        z.write(f, Path('medvision_research') / rel)
print(f'{out} ({out.stat().st_size / 1e6:.2f} Mo)')
