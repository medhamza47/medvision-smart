# Protocole figé — MedVision Smart (version 1, 3 décembre 2026)

## Partition

- Fichier : `splits/partition_strict_v1.csv`, SHA-256 `680902c74a297922719eb0a1eb9ccabb0328a0dcc9936a9ef6a240eb69b36c18`.
- 780 images BUSI (437 bénignes, 210 malignes, 133 normales), **aucune exclusion** ; masques multiples fusionnés par union.
- Groupes de quasi-doublons : composantes connexes d'un graphe dont les arêtes relient deux images si
  (a) la distance de Hamming entre empreintes DCT de 63 bits est ≤ 10, ou
  (b) la corrélation normalisée maximale (gris 64 × 64, recadrage central 48 × 48, décalage ± 8 px) est ≥ 0,95, ou
  (c) elles partagent l'empreinte moyenne 16 × 16 de la version précédente.
  Résultat : 589 groupes (contre 764), 151 groupes de plusieurs images (342 images), 9 groupes mélangeant des classes.
- Seuils fixés par inspection visuelle des paires les plus proches (`deep-learning/experiences_article/runs/inspection_*.png`).
- `StratifiedGroupKFold(10, shuffle=True, random_state=42)` : pli 0 = test, pli 1 = validation, plis 2–9 = entraînement.
  Effectifs : entraînement 613 (344/165/104), validation 86 (50/21/15), test 81 (43/24/14).
- Aucun groupe n'est partagé entre partitions (vérifié). Des vues différentes d'une même patiente peuvent subsister :
  BUSI ne fournit pas d'identifiant patient.

## Historique des changements

| Version | Date | Changement | Raison |
|---|---|---|---|
| 0 | nov. 2026 | Groupes = empreinte moyenne 16 × 16 (764 groupes), split 624/78/78 | version initiale de l'article |
| 1 | 1–3 déc. 2026 | Groupes stricts (graphe pHash + NCC), split 613/86/81 ; letterbox au lieu d'un redimensionnement déformant ; évaluation à la taille d'origine | audit : 29 des 78 images de test de la v0 avaient un quasi-doublon dans l'entraînement ; demandes de la fiche de remarques |

## Règles

1. Le test n'est utilisé que pour les chiffres rapportés, jamais pour un choix.
2. Sont choisis sur la validation : résolution de travail, hyperparamètres, seuil de probabilité, surface minimale, seuil de la branche de classification, tau, K, lambda, mu.
3. Les expériences principales (baseline, U-Net vs U-Net++, ARA) sont répétées avec 3 graines (42, 43, 44).
4. Toute modification de ce fichier ou de la partition crée une nouvelle version, documentée ci-dessus.
