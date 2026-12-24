# Suivi d'avancement — MedVision Smart (SAI-3, G3)

> **Dernière mise à jour : 5 décembre 2026**
> Ce fichier est mis à jour à la fin de chaque séance de travail : ce qui a été réalisé, ce qui manque, et le journal daté. Le détail technique est dans [equipe/suivi/00_ETAT_DU_PROJET.md](equipe/suivi/00_ETAT_DU_PROJET.md).

Légende : ✅ réalisé et vérifié · 🟡 prêt, reste à exécuter ou à compléter · ❌ manque

## En un coup d'œil

| Domaine | Réalisé | Manque |
|---|---|---|
| Deep Learning — étape 1 (notebook du cours) | code corrigé, partition stricte, rapport PDF généré | ❌ résultats du run **standard** (seul un run rapide de test a abouti) |
| Deep Learning — protocole révisé + ARA-U-Net++ | code complet, 11 tests, test de fumée des 72 runs, fusion, validation croisée | ❌ **campagne GPU** (≈ 30 h, 3 comptes Kaggle) |
| Article IEEE (anglais) | structure, méthode, références vérifiées, sections conditionnelles | 🟡 chiffres, figures et phrases bleues après la campagne ; auteurs, dépôt |
| JEE — conception (sprints 1 et 2) | complet | — |
| JEE — plateforme | 7 modules, IA, front, 15 conteneurs, e2e 41/41, Grafana, k6, CI | 🟡 modèles GPU à installer ; segmentation p95 2,6 s sous charge (objectif 2 s) |
| Rapport (français) | chapitres rédigés, validation et charge documentées | 🟡 chiffres après la campagne GPU et le run standard |
| Organisation du dépôt | `docs/` (documentation), `equipe/` (hors code), README | ❌ pas encore sur GitHub |

## ✅ Réalisé

### Deep Learning
- Audit des fuites : 29 des 78 images de test de l'ancien découpage avaient un quasi-doublon en entraînement.
- Partition stricte figée `partition_strict_v1.csv` (589 groupes, 613/86/81) et `PROTOCOLE.md`.
- Paquet `medvision_research` : letterbox, évaluation à la taille d'origine, 7 pertes, ARA-U-Net++, HD95/ASSD, niveau image, 3 graines, bootstrap apparié.
- 11 tests OK (cœur, fusion, validation croisée).
- Test de fumée de toutes les configurations E0–E6 (`results_smoke/`).
- Notebook de la campagne GPU réparé (JSON invalide) et paquet Kaggle régénéré.
- Fusion des 3 archives et vérification du plan de 72 runs (`fusionner_resultats.py`), testées sur archives simulées.
- Validation croisée par groupes prête : 5 plis, `run.py --fold`, `analyze_cv.py`, cellule bonus du notebook.
- Équivalence API ⇄ protocole : écart de Dice ≤ 1,2·10⁻³.

### JEE
- Sprint 1 (architecture) et Sprint 2 (BPMN, UML, SQL, API, événements).
- 7 modules Spring Boot, 24 tests unitaires (`mvn verify` OK), service FastAPI, front React.
- Docker Compose : 15 conteneurs.
- Validation de bout en bout : **41/41**, latence p50 437 ms / p95 659 ms (utilisateur seul).
- Grafana (8 panneaux, requêtes vérifiées sur Prometheus), Zipkin, bulkhead + disjoncteur + délai 10 s.
- Test de charge k6 : consultation p95 247 ms ✅ ; segmentation p95 2,6 s, 0 % d'erreur.
- CI GitHub Actions (5 jobs).

### Rédaction et organisation
- Références de l'article vérifiées sur Crossref.
- Section de validation croisée affichée automatiquement quand les résultats existent.
- Rapport : chapitre qualité, observabilité et tenue en charge.
- Dépôt rangé : [docs/](docs/README.md) (conception, livrables LaTeX) et [equipe/](equipe/README.md) (consignes, remarques, suivi).

## ❌ Ce qui manque (par priorité)

| # | Tâche | Qui | Comment | Bloque |
|---|---|---|---|---|
| 1 | **Campagne GPU** | les 3 étudiants | `deep-learning/medvision_research/notebooks/MedVision_GPU_Campaign.ipynb` sur Kaggle (≈ 10 h chacun) | article, rapport, modèles |
| 2 | Fusionner les 3 archives | 1 étudiant | `python fusionner_resultats.py <3 zips>` (vérifie les 72 runs, lance `analyze.py`) | article |
| 3 | **Run standard du notebook de l'étape 1** (interrompu le 4 déc. après U-Net, ≈ 2 h CPU) | ce poste | `python deep-learning/executer_notebook.py` puis `python deep-learning/exporter_resultats.py` | rapport de l'étape 1, chiffres du rapport |
| 4 | Finaliser les phrases bleues `\finalize{}` de l'article à partir des tableaux | 2 étudiants | après les étapes 1 et 2 | article |
| 5 | Ville, département, e-mails des auteurs ; lien du dépôt `\repo` | tous | `docs/02_livrables/article/article.tex` | article |
| 6 | Mettre le projet sur GitHub (active aussi la CI) | 1 étudiant | dépôt public ou partagé avec les encadrants | CI, `\repo` |
| 7 | Installer les modèles GPU dans la plateforme et relancer l'e2e | 1 étudiant | `export_model.py`, puis `docker compose down -v`, `up`, `e2e_platform.py` | démo finale |
| 8 | Compiler article et rapport sur Overleaf et relire | tous | téléverser `docs/02_livrables/article/` et `rapport/` | rendu |
| 9 | Validation croisée (bonus) | 1 compte Kaggle | cellule bonus du notebook (≈ 5 h GPU), puis `analyze_cv.py` | — |
| 10 | Capture de l'ouverture du disjoncteur dans Grafana pour la soutenance | 1 étudiant | arrêter `ai-inference` pendant une segmentation | soutenance |
| 11 | Évaluation externe (BrEaST ou BUS-UCLM), sans aucun réglage dessus | optionnel | — | — |

Limite connue, à présenter honnêtement : segmentation p95 2,6 s avec 10 requêtes simultanées sur une seule instance CPU d'`ai-inference`. L'exigence BNF3 (< 2 s par image) est tenue pour un utilisateur seul.

## Journal

| Date | Réalisé | Reste ouvert |
|---|---|---|
| jusqu'au 4 déc. 2026 | Notebook de l'étape 1 corrigé, audit des fuites, partition stricte, paquet `medvision_research` et test de fumée, plateforme JEE complète, e2e, article et rapport rédigés (chiffres en attente) | campagne GPU ; run standard de l'étape 1 lancé le 4 déc. |
| 5 déc. 2026 | Outil de fusion et de vérification du plan (étape 2) ; validation croisée par groupes ; notebook GPU réparé ; références vérifiées ; Grafana corrigé ; bulkhead implémenté ; k6 (3 goulets corrigés : inférence bloquante, GC, h2c) ; e2e revalidé 41/41 ; CI GitHub Actions ; dossiers `equipe/` et `docs/` ; ce fichier de suivi | campagne GPU ; run standard de l'étape 1 constaté **interrompu** (arrêt le 4 déc. à 1 h 41 après U-Net) ; auteurs ; GitHub ; Overleaf |
