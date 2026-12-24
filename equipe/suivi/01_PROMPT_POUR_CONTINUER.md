# Prompts pour continuer le projet avec une IA

Collez d'abord le **prompt de contexte**, puis **un seul prompt d'étape**. Vérifiez chaque étape (tests, exécution) avant de passer à la suivante.

## 0. Contexte (à coller à chaque nouvelle session)

```text
Projet de fin d'études MedVision Smart (Deep Learning + JEE), sujet SAI-3 : segmentation des lésions en
échographie mammaire (BUSI). Lis d'abord equipe/suivi/00_ETAT_DU_PROJET.md puis la fiche du professeur
equipe/remarques_encadrants/fiches/Remarques_MedVision.pdf.

Déjà fait et testé :
- deep-learning/medvision_research/ : protocole de recherche (partition stricte figée, letterbox, évaluation
  à la taille d'origine, 7 pertes, ARA-U-Net++ = Tversky adaptative + hard negative mining + branche de
  classification, HD95/ASSD, niveau image, calibration sur validation, 3 graines, bootstrap apparié).
  Commandes : python tests/test_core.py ; python run.py --list ; python run.py --group <E..> --seeds 42 43 44 ;
  python analyze.py (tableaux/figures/docs/02_livrables/article/results_en.tex) ; python export_model.py (vers ai-inference).
- jee/medvision-platform/ : 7 modules Spring Boot 3.5 / Spring Cloud 2025.0 (24 tests JUnit), jee/ai-inference
  (FastAPI), jee/medvision-web (React), docker-compose.yml, jee/e2e/e2e_platform.py (41/41 contrôles).
- docs/02_livrables/article/article.tex : article IEEE en anglais ; phrases en bleu (\finalize) à finaliser avec les résultats.
Règles : ne jamais régler un seuil/hyperparamètre sur le test ; ne pas écrire « meilleur » si l'IC apparié
contient 0 ; ne pas inventer de références ; réponses en français.
```

## Étape 1 — Lancer la campagne GPU (chaque étudiant sur son compte Kaggle)

```text
Aide-moi à exécuter deep-learning/medvision_research/notebooks/MedVision_GPU_Campaign.ipynb sur Kaggle
(GPU T4, Internet activé, dataset aryashah2k/breast-ultrasound-images-dataset ajouté en entrée).
Je suis l'étudiant N. Indique-moi exactement les cellules à exécuter pour ma part, comment vérifier qu'un
run s'est bien terminé (meta.json avec "summary") et comment récupérer l'archive des résultats.
```

## Étape 2 — Fusionner les résultats et produire l'analyse

Tout est automatisé ; placez les trois archives dans `deep-learning/medvision_research/` puis :

```bash
cd deep-learning/medvision_research
python fusionner_resultats.py medvision_results_etudiant1.zip medvision_results_etudiant2.zip medvision_results_etudiant3.zip
```

Lire ensuite `results/_analysis/fusion_report.md` : runs manquants / en échec (avec les commandes `run.py` pour les relancer), écarts de configuration (ex. un étudiant a utilisé une autre `SIZE` que la résolution retenue par E1), conflits. Relancer les runs manquants sur GPU, refusionner la nouvelle archive avec la même commande (les runs déjà présents sont sautés).

```text
J'ai lancé python fusionner_resultats.py sur les trois archives. Voici results/_analysis/fusion_report.md : [coller].
Explique-moi les runs manquants, en échec ou en écart de configuration et ce qu'il faut relancer.
```

## Étape 3 — Finaliser l'article

```text
Les résultats sont dans results/_analysis/ et docs/02_livrables/article/results_en.tex. Pour chaque \finalize{...} de
docs/02_livrables/article/article.tex, propose une phrase fondée UNIQUEMENT sur les tableaux (cite les valeurs et les IC).
Si une composante d'ARA n'améliore pas ou dégrade les petites lésions, dis-le. Puis retire \finalize.
Vérifie aussi les 4 références marquées « À VÉRIFIER » dans references.bib.
```

## Étape 4 — Remplacer les modèles de la plateforme

```text
Exporte les meilleurs modèles (U-Net capacité égale et ARA-U-Net++ graine 42, résolution retenue) avec
python export_model.py --out ../resultats/export_ai_inference --model unet=... --model unetpp=...,
relance docker compose up -d --build ai-inference, puis python jee/ai-inference/tests/test_api.py et
python jee/e2e/e2e_platform.py. Mets à jour le rapport E2E et la section Deployment de l'article.
```

## Étape 5 — Observabilité et CI

```text
Ajoute dans jee/medvision-platform/deploy/grafana/provisioning/dashboards/ un tableau Grafana (JSON) :
débit et latence p95 par service (http_server_requests_seconds), état du disjoncteur aiInference
(resilience4j_circuitbreaker_state), medvision_predictions_total par modèle, medvision_review_decisions_total,
latence ai-inference (medvision_ai_latency_seconds), profondeur des files RabbitMQ et des DLQ.
Puis un workflow GitHub Actions : mvn verify (tests + JaCoCo), pytest de medvision_research et ai-inference,
npm run build du front, build des images Docker.
```

## Étape 6 — Rapport et soutenance

```text
Mets à jour docs/02_livrables/rapport (français) avec : protocole v1 (fuites, letterbox, taille d'origine), ARA-U-Net++
et son ablation, implémentation JEE (modules, tests, captures de l'interface), validation de bout en bout
(jee/e2e/reports/E2E_REPORT.md). Puis prépare 16 diapositives selon equipe/suivi/02_GUIDE_SOUTENANCE.md.
```
