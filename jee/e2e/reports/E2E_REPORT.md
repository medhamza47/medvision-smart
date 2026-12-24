# Validation de bout en bout — 05/12/2026 10:49

**41/41 contrôles réussis.** Réponses REST complètes : `reports/e2e_20261205_104955.json`.

| Contrôle | Résultat | Détail |
|---|---|---|
| sans jeton -> 401 | ✅ |  |
| opérateur sur /api/reviews -> 403 | ✅ |  |
| /internal/** refusé par la passerelle | ✅ |  |
| import BUSI -> 202 | ✅ | 5 importés, 0 ignorés |
| import d'un examen -> 201 + Location | ✅ | EX-2026-000006 |
| doublon -> 409 | ✅ |  |
| fichier non image -> 415 | ✅ |  |
| champ identifiant refusé -> 400 | ✅ |  |
| code pseudonyme invalide -> 400 | ✅ |  |
| radiologue ne peut pas supprimer -> 403 | ✅ |  |
| prédiction c277f05b -> 201 | ✅ | COMPLETED |
| prédiction 383e0027 -> 201 | ✅ | COMPLETED |
| prédiction ac7008f9 -> 201 | ✅ | COMPLETED |
| prédiction 98c61489 -> 201 | ✅ | COMPLETED |
| prédiction 624599ef -> 201 | ✅ | COMPLETED |
| examen inconnu -> 404 | ✅ |  |
| image servie par URL présignée identique à l'original | ✅ |  |
| image servie par URL présignée identique à l'original | ✅ |  |
| image servie par URL présignée identique à l'original | ✅ |  |
| image servie par URL présignée identique à l'original | ✅ |  |
| image servie par URL présignée identique à l'original | ✅ |  |
| Dice plateforme = Dice service d'IA direct | ✅ | écart max 4.92e-06 sur 8 masques |
| une tâche de revue créée par segmentation (événement) | ✅ | 5/5 |
| 2e prise en charge -> 409 | ✅ |  |
| décision par un autre radiologue -> 403 | ✅ |  |
| version obsolète -> 409 | ✅ |  |
| VALIDATED -> 200 | ✅ |  |
| examen VALIDATED (événement review.completed) | ✅ | VALIDATED |
| masque corrigé de mauvaise taille -> 422 | ✅ |  |
| CORRECTED avec masque -> 200 | ✅ |  |
| REJECTED sans commentaire -> 400 | ✅ |  |
| REJECTED avec commentaire -> 200 | ✅ |  |
| examen REJECTED | ✅ | REJECTED |
| journal d'audit CREATED -> CLAIMED -> DECIDED | ✅ | ['CREATED', 'CLAIMED', 'DECIDED'] |
| historique de l'examen complet | ✅ | IMPORTED -> SEGMENTING -> SEGMENTED -> IN_REVIEW -> VALIDATED |
| statistiques d'accord humain/modèle alimentées | ✅ | [{"model": "UNETPP", "version": "unetpp_b32-seed42-20261203", "validated": 1, "corrected": 0, "rejected": 0, "acceptance |
| latence POST /api/predictions (2 modèles) mesurée | ✅ | médiane 437 ms, p95 659 ms (n=20) ; calcul ai-inference (U-Net++) : médiane 87 ms, p95 159 ms |
| IA indisponible -> 503 (ProblemDetail) | ✅ | [503, 503, 503, 503, 503, 503] |
| jobs FAILED historisés | ✅ | 6 jobs |
| statut de l'examen restauré (segmentation.failed) | ✅ | IN_REVIEW |
| relance après rétablissement -> 201 | ✅ | 201 |
