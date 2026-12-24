# MedVision Smart

Projet de recherche sur la segmentation des lésions mammaires en échographie à partir du jeu BUSI. Le dépôt contient la préparation des données, les modèles de référence et l’implémentation de l’approche ARA-U-Net++.

## Lancer la comparaison GPU

1. Sur Kaggle, importez `notebooks/MedVision_Kaggle_GPU_60ep.ipynb`. Ce notebook contient le code et la partition BUSI. Sur Colab, importez le dossier extrait et ouvrez `notebooks/MedVision_Smart_Colab_Kaggle.ipynb`. Renseignez `PROJECT_DIR` si le dossier doit être indiqué manuellement.
2. Activez un GPU et l’accès Internet pour l’installation des dépendances, le téléchargement de BUSI et celui des poids d’initialisation.
3. Exécutez les cellules dans l’ordre. La comparaison U-Net/U-Net++ à 512 px passe en premier, avec 16 et 32 filtres initiaux, puis avec un encodeur ResNet34 préentraîné commun. Le notebook lance ensuite l’étude des résolutions (96, 128, 256 et 512 px) et les modèles de référence.
4. Téléchargez `MedVision_resultats_GPU_60ep.zip` et conservez le notebook exécuté. Les CSV indiquent le nombre d’époques enregistrées, le Dice global, le Dice pour les petites lésions et le taux de fausses alarmes.

Le plafond est de 60 époques par modèle entraîné, avec arrêt anticipé après 12 époques sans amélioration. Les notebooks écrivent dans `outputs/gpu_60ep_512` et réutilisent les essais achevés de ce dossier lors d’une relance. Utilisez un nouveau dossier de sortie pour une répétition indépendante. Activez `RUN_EXTENDED` dans la première cellule de code pour comparer les fonctions de perte, régler ARA sur validation, effectuer l’ablation sur trois graines et évaluer le post-traitement.

Les notebooks à 60 époques lancent l’étude U-Net++ à 96, 128, 256 et 512 px dans la cellule `train('resolutions')`. Pour étendre cette liste, renseignez `EXTRA_RESOLUTIONS` dans la première cellule de code. Depuis le terminal, ajoutez les tailles à `data.resolutions` avant de relancer la préparation des données et la phase `resolutions`.

## Consulter les résultats disponibles

- `paper/MedVision_Bilan_experimental.pdf` résume les résultats mesurés et les expériences à terminer.
- `paper/MedVision_Smart_IEEE_FR.tex` est la source IEEE mise à jour à partir des CSV. Avec une installation LaTeX comprenant IEEEtran et Babel français, compilez depuis `paper/` avec `latexmk -pdf MedVision_Smart_IEEE_FR.tex`.
- `outputs/tables/` et `outputs/runs/` contiennent les résultats tabulaires, les historiques disponibles et les métriques par image. Les essais disponibles ont été réalisés à la graine 42. La comparaison U-Net/U-Net++ et les résultats ARA sur trois graines restent à produire.
- `configs/busi_partition.csv` fixe les affectations des 780 images aux ensembles d’entraînement, de validation et de test (624/78/78). Lors de la préparation, le script vérifie que le regroupement des quasi-doublons reste compatible avec la partition.

## Vérifier en local

Depuis le dossier contenant `pyproject.toml`, avec Python 3.10 ou plus récent et un environnement virtuel actif.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.verify_results
```

Pour entraîner depuis un terminal, copiez `configs/default.yaml` dans `configs/gpu_60ep.yaml` et réglez `project.output_dir` sur `outputs/gpu_60ep_512`. Le script utilise les images placées dans `data/BUSI` ou tente de les récupérer via KaggleHub.

```sh
python -m scripts.prepare_data --config configs/gpu_60ep.yaml --partition configs/busi_partition.csv
python -u -m scripts.run_experiments --config configs/gpu_60ep.yaml --stage fair --cloud
```

L’archive de diffusion contient le code, la partition, les notebooks et les résultats tabulaires. Le pipeline récupère les données BUSI et les poids d’initialisation dans la session d’exécution.
