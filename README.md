# MedVision Smart — SAI-3 (Deep Learning + JEE)

Segmentation des lésions en échographie mammaire (BUSI) : protocole d'évaluation sans fuite, **ARA-U-Net++** (réduction des fausses alarmes sans perte sur les petites lésions), et plateforme **microservices Spring Boot** avec service d'inférence FastAPI et validation humaine de chaque masque.

## Par où commencer

| Je veux… | Ouvrir |
|---|---|
| Savoir ce qui est réalisé / ce qui manque | [SUIVI_AVANCEMENT.md](SUIVI_AVANCEMENT.md) (détail : [00_ETAT_DU_PROJET.md](equipe/suivi/00_ETAT_DU_PROJET.md)) |
| Continuer avec une IA | [01_PROMPT_POUR_CONTINUER.md](equipe/suivi/01_PROMPT_POUR_CONTINUER.md) |
| Préparer la soutenance | [02_GUIDE_SOUTENANCE.md](equipe/suivi/02_GUIDE_SOUTENANCE.md) |
| Viser 20/20 | [03_AMELIORATIONS_POUR_20.md](equipe/suivi/03_AMELIORATIONS_POUR_20.md) |
| Lire les remarques des encadrants | [Remarques_MedVision.pdf](equipe/remarques_encadrants/fiches/Remarques_MedVision.pdf), [medvision.docx](equipe/remarques_encadrants/relecture_article/medvision.docx) |
| Documents d'équipe (consignes, remarques, suivi) | [equipe/](equipe/README.md) |
| Toute la documentation (conception, livrables, rapports générés) | [docs/](docs/README.md) |
| Lancer la campagne GPU | [deep-learning/medvision_research/notebooks/MedVision_GPU_Campaign.ipynb](deep-learning/medvision_research/notebooks/MedVision_GPU_Campaign.ipynb) |
| Comprendre le protocole | [deep-learning/medvision_research/README.md](deep-learning/medvision_research/README.md), [PROTOCOLE.md](deep-learning/medvision_research/PROTOCOLE.md) |
| Notebook de l'étape 1 | [deep-learning/MedVision_Etape1_SAI3.ipynb](deep-learning/MedVision_Etape1_SAI3.ipynb) |
| Démarrer la plateforme | [jee/medvision-platform/](jee/medvision-platform/) (voir ci-dessous) |
| Résultats de la validation de bout en bout | [jee/e2e/reports/E2E_REPORT.md](jee/e2e/reports/E2E_REPORT.md) |
| Article (anglais, IEEE) / rapport (français) | [docs/02_livrables/article/article.tex](docs/02_livrables/article/article.tex), [docs/02_livrables/rapport/main.tex](docs/02_livrables/rapport/main.tex) |

## Arborescence

```
deep-learning/
  MedVision_Etape1_SAI3.ipynb     étape 1 : 6 méthodes, découpage strict (livrable du cours)
  executer_notebook.py             exécution non interactive du notebook
  exporter_resultats.py            résultats du notebook -> docs/02_livrables/rapport
  medvision_research/              protocole révisé + ARA-U-Net++ (mvr/), run.py, analyze.py, export_model.py,
                                   splits/ (partition figée), tests/, notebooks/ (campagne GPU)
  experiences_article/             audit des quasi-doublons (inspection visuelle, distances)
jee/
  medvision-platform/              7 modules Maven (common, discovery, config, gateway, exam-image,
                                   segmentation, mask-review), docker-compose.yml, deploy/ (Keycloak, Grafana…)
  ai-inference/                    service FastAPI (TorchScript), tests dont équivalence API ⇄ recherche
  medvision-web/                   interface React + TypeScript
  e2e/                             validation de bout en bout (41 contrôles) et rapports
  infra/                           infrastructure seule (bases, Prometheus) pour le développement
docs/                              documentation du projet (index : docs/README.md)
  01_conception/                   sprint1_architecture/, sprint2_conception_detaillee/ (BPMN, UML, SQL, API, événements)
  02_livrables/                    article/ (IEEE, anglais), rapport/ (français) — LaTeX
equipe/                            documents de l'équipe hors code : consignes/, remarques_encadrants/, suivi/
```

## Démarrer la plateforme

```bash
cd jee/medvision-platform
mvn -q package -DskipTests                       # JAR des 7 modules (Java 21)
(cd ../medvision-web && npm install && npm run build)
docker compose up -d --build                     # 15 conteneurs
python ../e2e/e2e_platform.py                    # 41 contrôles ; GATEWAY_URL si le port 8080 est changé
docker compose --profile load run --rm k6        # charge BNF3 (10 + 10 utilisateurs, 2 min) ; K6_VUS, K6_DURATION
```

Intégration continue : [.github/workflows/ci.yml](.github/workflows/ci.yml) (Maven + JaCoCo, tests Python, front, images Docker).

Interface : http://localhost:5173 (comptes de démonstration `operateur1`, `radiologue1`, `datascientist1`, `admin1`, mot de passe `Demo!2026`). Keycloak : http://localhost:8180 · Eureka : http://localhost:8761 · RabbitMQ : http://localhost:15672 · MinIO : http://localhost:9001 · Grafana : port `GRAFANA_PORT` · Zipkin : http://localhost:9411.

## Reproduire la recherche

```bash
cd deep-learning/medvision_research
pip install -r requirements.txt
python tests/test_core.py
python run.py --list
python run.py --group E5_ablation --seeds 42 43 44    # sur GPU de préférence
python analyze.py                                     # tableaux, figures, docs/02_livrables/article/results_en.tex
```
