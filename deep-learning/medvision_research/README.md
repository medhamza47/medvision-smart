# medvision_research — protocole expérimental révisé (fiche de remarques du professeur)

Paquet Python qui réalise **toutes** les demandes de la fiche `equipe/remarques_encadrants/fiches/Remarques_MedVision.pdf` sur le jeu BUSI.

## Ce que fait chaque demande de la fiche

| Fiche | Implémentation |
|---|---|
| 1.1 Résolution 96/128/256/512 | `E1_resolution` (U-Net++ 32 filtres, mêmes conditions ; batch 4 à 512 px pour tenir sur un T4) |
| 1.1 Proportions + padding, bilinéaire / plus proche voisin | `mvr/data.py` : `letterbox_image` (bilinéaire), `letterbox_mask` (plus proche voisin) ; le padding est exclu des pertes et des prédictions |
| 1.1 Évaluation dans les dimensions d'origine | `to_original` : retrait du padding puis retour bilinéaire des probabilités ; **toutes** les métriques sont calculées à la taille d'origine |
| 1.1 Lésions qui disparaissent | `vanishing_report` → `results/E0_data/vanishing_lesions.csv` (0 image perdue de 64 à 512 px ; la règle « garder un pixel » est supprimée) |
| 1.2 GPU, 50–100 époques, patience 10–15, meilleurs poids | `mvr/train.py` : 100 époques max, patience 15, restauration des meilleurs poids, ReduceLROnPlateau, précision mixte |
| 1.2 Capacité 16/32 filtres, lr adapté, augmentations réalistes | `E2b_optimized` (2 largeurs × 2 lr) ; `mvr/augment.py` (rotation, échelle, contraste, gamma, speckle, flou) |
| 1.2 Courbes perte et Dice train/validation | `history.csv` de chaque run → `fig_curves` |
| 1.2 U-Net vs U-Net++ à capacité égale, puis configurations optimisées | `E2_capacity` (U-Net 35 filtres ≈ U-Net++ 32 filtres en paramètres) et `E2b_optimized` (séparés) |
| 1.2 Pré-entraînement avec le même encodeur ; YOLO pré-entraîné | `E6_pretrained` (ResNet34 ImageNet pour U-Net **et** U-Net++), `E0_references` (YOLO11n-seg COCO et sans pré-entraînement) |
| 1.3 Quasi-doublons, partition figée | `splits/partition_strict_v1.csv` (SHA-256 `680902c7…`), groupes = composantes connexes pHash ≤ 10 ou NCC ≥ 0,95 ; voir `PROTOCOLE.md` |
| 1.3 Réglages uniquement sur validation | seuil, surface minimale, seuil de la branche de classification, tau/K/lambda/mu, résolution : tous choisis sur validation |
| 1.3 ≥ 3 graines, IC apparié | `--seeds 42 43 44` ; `analyze.py` : différence par image moyennée sur les graines, bootstrap apparié par groupes, Wilcoxon, variabilité entre graines |
| 2.1 Pertes BCE, Dice, BCE+Dice, Focal, Tversky (3 couples), Focal Tversky | `E3_losses`, `mvr/losses.py` |
| 2.2 HD95, ASSD, niveau image, surface faussement segmentée, lésions manquées, détection vs localisation | `mvr/metrics.py` (conventions en tête de fichier) |
| 2.2 Tailles définies sur train, classes avec effectifs | `analyze.py` : terciles de surface relative calculés sur l'entraînement |
| 2.2 Exemples correct / sous / sur / manquée / fausse alarme | `fig_gallery`, `fig_error_categories` |
| 2.2 Seuil et petites composantes ; compromis sensibilité/FA ; sensibilité comparable | points `raw`, `thr`, `post` ; `sens_fa_curve.csv` → `fig_sens_fa`, `tabIsoSens` |
| 2.2 mAP clarifiée | instances = composantes connexes du masque seuillé, score = probabilité moyenne ; YOLO : confiance max par pixel. Dice/IoU restent principales |
| 3 ARA-U-Net++ | `loss='ara'` : BCE + Tversky adaptative (bêta_i = 0,5 + 0,3 exp(−r_i/tau)) + lambda·HN (top-K % des pixels des images normales) + mu·classification (branche GAP sur le goulot) |
| 4.1 Ablation (7 configurations) | `E5_ablation` : U0, U1, A, B, C, D, ARA ; 3 graines pour U0, U1 et ARA ; comparaison au post-traitement |
| 4.2 Généralisation | validation croisée par groupes : `make_cv_splits.py`, `run.py --fold`, `analyze_cv.py` (voir plus bas) ; évaluation externe à faire |

## Utilisation

```bash
pip install -r requirements.txt
python -m pytest -q tests                     # 11 tests (cœur, fusion des résultats, validation croisée), sans BUSI
python run.py --list                          # registre des expériences, résolution et paramètres ARA retenus
python run.py --smoke                         # test de fumée de toutes les configurations (CPU)
python run.py --group E1_resolution --seeds 42 43 44
python analyze.py                             # tableaux, figures et ../../docs/02_livrables/article/results_en.tex
```

Sur GPU : `notebooks/MedVision_GPU_Campaign.ipynb` (Kaggle ou Colab), avec la répartition entre les trois étudiants.

**Fusion des archives des trois comptes (étape 2)** :

```bash
python fusionner_resultats.py medvision_results_etudiant1.zip medvision_results_etudiant2.zip medvision_results_etudiant3.zip
```

Extrait les runs dans `results/` (préfixe détecté, `_analysis`/`_latex` locaux ignorés, run terminé jamais écrasé, conflits signalés), vérifie le plan du notebook (72 runs : manquants, en échec, écarts de configuration dont la résolution retenue par E1 et les paramètres ARA retenus par E4), écrit `results/_analysis/fusion_report.md` et `plan_status.csv` avec les commandes `run.py` pour compléter, puis lance `analyze.py`. `--check-only` vérifie sans extraire ; code de sortie 1 si le plan est incomplet.

**Validation croisée stratifiée par groupes (fiche §4.2, bonus du notebook)** :

```bash
python make_cv_splits.py                       # déjà fait : splits/cv5/partition_fold{0..4}.csv (versionnés)
python run.py --fold 0 --group E5_ablation --seeds 42 --only U0_bce_dice,ARA_full   # idem pour les plis 1 à 4
python analyze_cv.py                           # results_cv/_analysis/ et ../../docs/02_livrables/article/results_cv_en.tex
```

Plis par groupes de quasi-doublons, stratifiés par classe ; chaque image est testée une fois (les 133 normales comptent pour les fausses alarmes). `--fold` sélectionne la partition par `MVR_PARTITION` et écrit dans `results_cv/fold<k>/` ; la résolution et les paramètres ARA restent ceux retenus sur la validation de `results/`, les seuils sont recalibrés sur la validation de chaque pli. `analyze_cv.py` donne la différence de Dice appariée sur toutes les images (IC par bootstrap des groupes, Wilcoxon), les fausses alarmes (IC de Wilson, McNemar exact) et `\tabCV`, que l'article affiche automatiquement si `results_cv_en.tex` existe. Archive du notebook : décompresser `medvision_results_cv_<compte>.zip` dans `results_cv/`. Limite : sélection non imbriquée (hyperparamètres choisis une fois sur la partition figée).

**Kaggle sans GitHub** : `python make_kaggle_bundle.py` produit `../medvision_research.zip` (≈ 80 Ko). Sur Kaggle : *Create → New Dataset*, téléverser le zip, puis dans le notebook *Add Input* ce dataset et `aryashah2k/breast-ultrasound-images-dataset`, accélérateur *GPU T4 x2*, *Internet on*. Le notebook trouve le paquet tout seul.

## Organisation des résultats

`results/<groupe>/<configuration>/seed<N>/` contient `meta.json` (configuration, temps, latence p50/p95, calibration, résumés), `history.csv`, `best_weights.pt` (fp16), `predictions.npz` (probabilités validation/test quantifiées sur 8 bits), `test_per_image_{raw,thr,post,gate}.csv` et `sens_fa_curve.csv`. Ces fichiers constituent le matériel de reproductibilité demandé (§5).
