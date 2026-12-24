"""Exécute le notebook de l'étape 1 sans interface et enregistre toutes les sorties dans le fichier.

    python executer_notebook.py [standard|rapide|approfondi]

Les résultats vont dans medvision_resultats/<profil>_<date>/ ; le notebook exécuté remplace
MedVision_Etape1_SAI3.ipynb (une copie sans sorties est gardée dans MedVision_Etape1_SAI3_source.ipynb).
"""
import os
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ICI = Path(__file__).resolve().parent
NB = ICI / 'MedVision_Etape1_SAI3.ipynb'
SOURCE = ICI / 'MedVision_Etape1_SAI3_source.ipynb'

if __name__ == '__main__':
    profil = sys.argv[1] if len(sys.argv) > 1 else 'standard'
    os.environ['MEDVISION_PROFIL'] = profil
    if not SOURCE.exists():
        shutil.copy2(NB, SOURCE)
    nb = nbformat.read(SOURCE, as_version=4)
    t = time.time()
    client = NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': str(ICI)}})
    try:
        client.execute()
        print(f'SUCCES en {time.time() - t:.0f} s', flush=True)
    finally:
        nbformat.write(nb, NB)
