# Ce qui reste pour viser 20/20

Classé par priorité. Le bloc 1 conditionne la note : sans résultats GPU, la contribution ARA n'est pas démontrée.

## Bloc 1 — Indispensable

| # | Action | Qui | Effort |
|---|---|---|---|
| 1 | **Lancer la campagne GPU** (`medvision_research/notebooks/MedVision_GPU_Campaign.ipynb`), répartie entre les 3 comptes Kaggle | les 3 | ≈ 10 h GPU chacun |
| 2 | Fusionner les résultats : `python fusionner_resultats.py <3 zips>` (vérifie les 72 runs, lance `analyze.py`) | 1 | 15 min |
| 3 | Finaliser les phrases bleues `\finalize{}` de l'article **à partir des tableaux** ; ne pas écrire « meilleur » si l'IC apparié contient 0 | 1 + 2 | 3 h |
| 4 | ✅ Fait le 5 déc. (Crossref) : pages de Lin 2017 corrigées (2999–3007, pagination IEEE), DOI de Zhou 2021 ajouté | — | — |
| 5 | Compléter ville, département et e-mails dans `article.tex` ; renseigner `\repo` | tous | 10 min |
| 6 | Mettre le code sur GitHub (dépôt public ou partagé avec les encadrants) : la fiche exige code, partitions, poids, prédictions | 1 | 30 min |
| 7 | Remplacer les modèles de démonstration de la plateforme par les modèles GPU (`export_model.py`) et relancer `jee/e2e/e2e_platform.py` | 3 | 1 h |
| 8 | Compiler article et rapport sur Overleaf, relire chaque page | tous | 1 h |

## Bloc 2 — Fort impact

| # | Action | Gain |
|---|---|---|
| 9 | 🟡 Outillage prêt et testé (`make_cv_splits.py`, `run.py --fold`, `analyze_cv.py`, cellule bonus du notebook, section conditionnelle de l'article) : **reste ≈ 5 h GPU** | robustesse, 133 normales au lieu de 14 |
| 10 | Évaluation externe sur BrEaST ou BUS-UCLM **sans aucun réglage dessus**, après vérification des annotations et de l'indépendance | généralisation (fiche §4.2) |
| 11 | ✅ Tableau Grafana provisionné ; corrigé le 5 déc. (histogrammes HTTP, étiquette `application`, métriques du disjoncteur). Reste : capture de l'ouverture du disjoncteur pour la soutenance | démonstration de l'observabilité |
| 12 | ✅ `.github/workflows/ci.yml` (5 jobs) : actif dès que le dossier est poussé sur GitHub | qualité industrielle |
| 13 | ✅ `jee/e2e/load/predictions.js` : `docker compose --profile load run --rm k6` | exigence BNF3 |

## Bloc 3 — Pour se démarquer

| # | Action |
|---|---|
| 14 | Supervision profonde d'U-Net++ (option `deep_supervision` déjà dans `mvr/models.py`) et élagage à l'inférence |
| 15 | Calibration des probabilités (temperature scaling) et carte d'incertitude affichée au radiologue |
| 16 | Boucle d'apprentissage actif : réentraîner avec les masques corrigés par les radiologues (bucket `corrected-masks`) |
| 17 | Déploiement Kubernetes (manifests ou Helm) |

## Erreurs à éviter

- Choisir un seuil, une résolution ou un hyperparamètre sur le **test** (tout est déjà fait sur la validation : ne pas « corriger » après coup).
- Comparer U-Net et U-Net++ sans rappeler que U-Net++ a plus de paramètres : citer la comparaison à capacité égale.
- Attribuer un gain à une composante d'ARA sans la ligne correspondante de l'ablation.
- Présenter BUSI comme clinique ou l'outil comme diagnostique.
- Laisser des chiffres différents entre `results_en.tex`, l'article, le rapport et les diapositives.
