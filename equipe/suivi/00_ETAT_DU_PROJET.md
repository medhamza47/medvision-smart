# État du projet MedVision Smart (SAI-3) — 4 décembre 2026

Projet de fin d'études (Deep Learning + JEE). Sujet : segmentation des lésions en échographie mammaire (BUSI), U-Net / U-Net++, plateforme microservices avec contrôle humain.
Légende : ✅ fait et vérifié · 🟡 prêt, à exécuter ou à compléter par vous · ❌ pas fait

## 1. Ce que le professeur a demandé (et où c'est traité)

| Source | Demande | Où |
|---|---|---|
| `equipe/consignes/Taches Projet MS.pdf` | Sprints 1 et 2 JEE (T1.1–T2.15) | `docs/01_conception/sprint1_architecture/`, `docs/01_conception/sprint2_conception_detaillee/` ✅ |
| `equipe/consignes/consigne_etape1_comparaison_algorithmes.png` | Comparer ≥ 4 algorithmes, pipeline reproductible, rapport | `deep-learning/MedVision_Etape1_SAI3.ipynb` ✅ |
| `equipe/remarques_encadrants/relecture_article/medvision.docx` (relecture de l'article) | Statistiques appariées, fuites, images normales, comparaison contrôlée, références, figures en anglais, affiliations | voir §3 |
| `equipe/remarques_encadrants/fiches/Remarques_MedVision.pdf` (fiche officielle) | Résolution 96–512 + letterbox + évaluation taille d'origine, GPU 50–100 époques, capacité égale, pré-entraînement, 6 pertes, HD95/ASSD, niveau image, **ARA-U-Net++** + ablation, rédaction | `deep-learning/medvision_research/` 🟡 (code prêt et testé, campagne GPU à lancer) |
| Autres fiches (`equipe/remarques_encadrants/fiches/`) | Attentes communes : plateforme validée de bout en bout, équivalence notebook ⇄ API, latence p50/p95 | `jee/e2e/` ✅ |

## 2. Deep Learning

| Élément | État | Détail |
|---|---|---|
| Notebook étape 1 (6 méthodes) | ✅ | Livrable du cours. Corrigé pour utiliser les groupes stricts de quasi-doublons (pHash/NCC, même partition que le paquet de recherche), avec sensibilité/spécificité par image, bootstrap apparié par groupes, ablation du post-traitement et export TorchScript. Exécution complète sur CPU **interrompue** le 4 déc. à 1 h 41 après U-Net (`medvision_resultats/standard_20261204_011123_210838/`) : à relancer (`deep-learning/executer_notebook.py` puis `exporter_resultats.py`) ; `deep-learning/resultats/` contient pour l'instant un run rapide de test. Les résultats de l'article viennent du paquet de recherche ci-dessous. |
| Audit des fuites | ✅ | 29 des 78 images de test de l'ancien découpage avaient un quasi-doublon en entraînement ; une paire est la même image avec deux masques différents (`deep-learning/experiences_article/runs/inspection_*.png`). |
| Partition stricte figée | ✅ | `medvision_research/splits/partition_strict_v1.csv` (589 groupes, 613/86/81) + `PROTOCOLE.md` |
| Paquet `medvision_research` | ✅ | letterbox, évaluation à la taille d'origine, 7 pertes, ARA (Tversky adaptative + HN + classification), HD95/ASSD, niveau image, calibration sur validation, 3 graines, bootstrap apparié, figures/tableaux en anglais ; **11 tests OK** (cœur, fusion, validation croisée) ; validation croisée par groupes prête (`make_cv_splits.py`, `run.py --fold`, `analyze_cv.py`), ≈ 5 h GPU à lancer |
| Lésions qui disparaissent au redimensionnement | ✅ | 0 image perdue de 64 à 512 px ; composantes secondaires perdues : 25 → 7 (`results/E0_data/vanishing_lesions.csv`) |
| Test de fumée de **toutes** les configurations (E0–E6) | ✅ | `results_smoke/` : garantit que la campagne GPU s'exécute sans erreur |
| **Campagne GPU** (E1 résolution, E2 capacité, E3 pertes, E4 réglage ARA, E5 ablation, E6 pré-entraînement) | ❌ **à lancer par vous** | `medvision_research/notebooks/MedVision_GPU_Campaign.ipynb` (Kaggle/Colab), répartition entre les 3 étudiants ≈ 30 h GPU. Notebook réparé le 5 déc. (JSON invalide : guillemets non échappés dans la cellule `pip install`) ; paquet Kaggle `medvision_research.zip` régénéré |
| Fusion des archives + vérification du plan (étape 2) | ✅ prêt / ❌ archives non reçues | `medvision_research/fusionner_resultats.py` : testé sur 3 archives simulées à partir de `results_smoke/` (fusion, doublons, conflit, run inachevé remplacé, 72 runs vérifiés, `analyze.py` OK) |
| Modèles de démonstration CPU (préliminaires) | 🟡 | entraînés sur ce poste (128 px) pour la démo de la plateforme ; à remplacer par les modèles GPU |
| Équivalence API ⇄ protocole | ✅ | écart de Dice ≤ 1,2·10⁻³ sur 15 images × 2 modèles (`jee/ai-inference/tests/test_api.py`) |

## 3. Article (anglais, format IEEE)

| Élément | État |
|---|---|
| Recentré sur ARA-U-Net++ (titre proposé par le professeur) | ✅ `docs/02_livrables/article/article.tex` |
| Chiffres automatiques (`results_en.tex` produit par `analyze.py`) | 🟡 après la campagne GPU ; d'ici là « [GPU] » en rouge |
| Phrases d'interprétation | 🟡 en **bleu** (`\finalize{...}`) : à relire avec les vrais résultats, puis retirer la couleur |
| Références | ✅ toutes vérifiées : les 4 dernières sur Crossref le 5 déc. (Lin 2017 : pages corrigées en 2999–3007 ; Zhou 2021 : DOI ajouté, auteurs complétés) ; article et rapport alignés |
| Figures réelles en anglais | 🟡 générées par `analyze.py` dans `docs/02_livrables/article/figures/` |
| Affiliations | 🟡 EMSI renseignée ; **ville et e-mails à compléter** |
| Lien du dépôt | 🟡 `\repo` dans `article.tex` |

## 4. JEE

| Élément | État | Détail |
|---|---|---|
| Sprint 1 (architecture) | ✅ | mis à jour avec les décisions d'implémentation |
| Sprint 2 (conception) | ✅ | BPMN, UML, SQL, API, événements ; file ordonnée `exam.status.q` ajoutée |
| Code Spring Boot (7 modules) | ✅ | `jee/medvision-platform/` : common, discovery, config, gateway, exam-image, segmentation, mask-review |
| Tests unitaires Java | ✅ | **24 tests** (machine à états, validation d'image, Dice/IoU, statuts de job, panne d'IA, règles de revue, sécurité par rôle) — `mvn test` |
| Service `ai-inference` (FastAPI) | ✅ | letterbox + calibration, métriques Prometheus, image Docker hors ligne |
| Front React (`jee/medvision-web`) | ✅ | OIDC/PKCE, examens, superposition des masques, file de revue, correction au pinceau, statistiques |
| Docker Compose complet (15 conteneurs) | ✅ | Keycloak, PostgreSQL, RabbitMQ, MinIO, Eureka, Config, Gateway, 3 services, IA, front, Prometheus, Grafana, Zipkin |
| **Validation de bout en bout** | ✅ | **41/41 contrôles** (`jee/e2e/reports/E2E_REPORT.md`) : sécurité, validations, revue, équivalence, latence p50 437 ms / p95 659 ms (utilisateur seul, CPU) ; revalidé le 5 déc. après les corrections, résilience (503 puis relance) |
| Tableau de bord Grafana | ✅ | `deploy/grafana/provisioning/dashboards/medvision-overview.json` (8 panneaux). Corrigé le 5 déc. : histogrammes `http.server.requests` et étiquette `application` (config partagée), `resilience4j-micrometer` (sinon aucune métrique de disjoncteur) |
| CI GitHub Actions | ✅ prêt | `.github/workflows/ci.yml` : `mvn verify` + JaCoCo, tests Python (recherche, ai-inference), build du front, `docker compose build` ; s'exécute dès le premier push sur GitHub |
| Cloisonnement de l'appel à l'IA | ✅ | bulkhead sémaphore explicite (4 appels, attente 10 s), conforme au Sprint 1 ; documents de conception alignés (délai 10 s) |
| Test de charge k6 (BNF3) | ✅ / 🟡 | `prepare_load.py` puis `docker compose --profile load run --rm k6` (10 + 10 utilisateurs, 2 min). Consultation p95 247 ms ✅ (BNF3 < 300 ms) ; segmentation p95 2,6 s avec 10 requêtes simultanées (objectif 2 s non tenu sur une seule instance CPU d'ai-inference ; BNF3 « < 2 s par image » tenu en utilisateur seul). Trois goulets corrigés : inférence bloquante dans la boucle uvicorn, pauses GC de segmentation-service (768 Mo, ParallelGC, C2), montée h2c refusée + client IA non tracé |

## 5. Particularités de CE poste (à ne pas reproduire ailleurs)

- Inspection TLS (antivirus/proxy) : Maven avec `MAVEN_OPTS=-Djavax.net.ssl.trustStoreType=Windows-ROOT`, npm avec `NODE_OPTIONS=--use-system-ca`, Python avec `truststore` (chargé automatiquement par `mvr`).
- Les conteneurs n'ont pas d'accès Internet : `ai-inference` se construit hors ligne (`jee/ai-inference/prepare_wheels.sh`).
- Docker Hub instable : image MinIO surchargée par `jee/medvision-platform/.env` (`MINIO_IMAGE`), image Java prise sur le miroir officiel `public.ecr.aws`.
- Git Bash convertit les chemins `/scripts/...` passés à `docker compose run` : préfixer par `MSYS_NO_PATHCONV=1` (sans objet pour la commande k6 par défaut, qui n'a pas d'argument).
- `e2e_platform.py` exige une plateforme vierge (`docker compose down -v`) et `GATEWAY_URL=http://localhost:18080` sur ce poste.
- Ports 3000, 8080, 8088 déjà pris : `.env` utilise `GRAFANA_PORT=3001`, `GATEWAY_PORT=18080` ; le front (http://localhost:5173) relaie `/api` lui-même, donc il n'est pas concerné.
