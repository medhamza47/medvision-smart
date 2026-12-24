# Documentation — MedVision Smart

Toute la documentation du projet, de la conception aux livrables. Les documents d'équipe (consignes, remarques des encadrants, suivi) sont dans [`equipe/`](../equipe/README.md).

```
docs/
├── 01_conception/                      JEE — ce qui est construit et pourquoi
│   ├── sprint1_architecture/           Sprint 1 : architecture microservices
│   │   ├── SPRINT1_Architecture_Microservices.md
│   │   └── diagrammes/                 architecture_globale.puml, deploiement.puml
│   └── sprint2_conception_detaillee/   Sprint 2 : conception détaillée
│       ├── SPRINT2_Conception_Detaillee.md
│       ├── bpmn/                       P1 import, P2 segmentation comparative, P3 revue experte (+ _generateur/)
│       ├── uml/                        cas d'utilisation, classes, séquences, architecture interne (PlantUML)
│       └── sql/                        schémas des 3 bases (exam, segmentation, review)
└── 02_livrables/                       ce qui est rendu (LaTeX)
    ├── article/                        article IEEE en anglais (article.tex, references.bib, figures/)
    └── rapport/                        rapport en français (main.tex, chapitres/, figures/)
```

## 01_conception — sprints JEE

| Document | Contenu |
|---|---|
| [Sprint 1 — architecture](01_conception/sprint1_architecture/SPRINT1_Architecture_Microservices.md) | Domaines, découpage en services, technologies, bases, communications, sécurité, résilience, déploiement |
| [Sprint 2 — conception détaillée](01_conception/sprint2_conception_detaillee/SPRINT2_Conception_Detaillee.md) | Processus BPMN, UML, modèle de données, API, événements |

Les fichiers `.bpmn` s'ouvrent sur bpmn.io et les `.puml` avec PlantUML. Les scripts de `sql/` décrivent la conception ; les migrations réellement exécutées sont celles de Flyway, dans `jee/medvision-platform/*/src/main/resources/db/migration/`.

## 02_livrables — article et rapport

| Livrable | Fichier principal | Compilation |
|---|---|---|
| Article IEEE (anglais) | [article/article.tex](02_livrables/article/article.tex) | Overleaf : téléverser tout le dossier `article/` (pdfLaTeX + BibTeX) |
| Rapport (français) | [rapport/main.tex](02_livrables/rapport/main.tex) | `pdflatex main ; biber main ; pdflatex main` ×2, ou Overleaf avec tout le dossier `rapport/` |

Une partie de ces dossiers est **générée par le code**. Il ne faut pas modifier ces fichiers à la main : relancer le script qui les produit.

| Fichier généré | Produit par |
|---|---|
| `article/results_en.tex`, `article/figures/fig_*.pdf` (copiés aussi dans `rapport/`) | `deep-learning/medvision_research/analyze.py` |
| `article/results_cv_en.tex` (validation croisée, affichée si présente) | `deep-learning/medvision_research/analyze_cv.py` |
| `rapport/resultats_auto.tex`, figures de l'étape 1 dans `rapport/figures/` | `deep-learning/exporter_resultats.py` |

Tant que ces fichiers n'existent pas, `results_placeholders.tex` et `resultats_placeholders.tex` permettent de compiler.

## Documentation conservée près du code

Ces documents restent à côté du code qu'ils décrivent, ou là où un script les écrit :

| Document | Emplacement | Raison |
|---|---|---|
| Vue d'ensemble, démarrage | [README.md](../README.md) | Point d'entrée du dépôt |
| Protocole expérimental, partition figée | [PROTOCOLE.md](../deep-learning/medvision_research/PROTOCOLE.md) | Versionné avec `splits/partition_strict_v1.csv` (empreinte SHA-256) |
| Paquet de recherche, campagne GPU, fusion | [medvision_research/README.md](../deep-learning/medvision_research/README.md) | Mode d'emploi des scripts |
| Service d'inférence | [ai-inference/README.md](../jee/ai-inference/README.md) | Mode d'emploi du service |
| Rapport de validation de bout en bout | [E2E_REPORT.md](../jee/e2e/reports/E2E_REPORT.md) | Écrit par `jee/e2e/e2e_platform.py` (avec les rapports k6) |
| Rapport de l'étape 1 (PDF) | [Rapport_MedVision_Etape1.pdf](../deep-learning/resultats/Rapport_MedVision_Etape1.pdf) | Produit par le notebook de l'étape 1 |
