# Sprint 2 — Conception détaillée des microservices MedVision Smart

> Objectif : modélisation fonctionnelle, comportementale et structurelle du système et de chaque microservice (tâches **T2.1 à T2.15**).
> Prérequis : [Sprint 1](../sprint1_architecture/SPRINT1_Architecture_Microservices.md).

| Livrable demandé | Fichiers |
|---|---|
| BPMN des processus métiers (projet) | [bpmn/](bpmn/) — `P1_import_examen.bpmn`, `P2_segmentation_comparative.bpmn`, `P3_revue_experte.bpmn` (ouvrir sur <https://demo.bpmn.io>) |
| Diagramme global des cas d'utilisation | [uml/uc_global.puml](uml/uc_global.puml) |
| Cas d'utilisation par microservice | [uml/uc_exam_image.puml](uml/uc_exam_image.puml), [uml/uc_segmentation.puml](uml/uc_segmentation.puml), [uml/uc_mask_review.puml](uml/uc_mask_review.puml) |
| Diagrammes de classes par microservice | [uml/classes_exam_image.puml](uml/classes_exam_image.puml), [uml/classes_segmentation.puml](uml/classes_segmentation.puml), [uml/classes_mask_review.puml](uml/classes_mask_review.puml) |
| Diagrammes de séquence | [uml/seq_1_import.puml](uml/seq_1_import.puml), [uml/seq_2_segmentation.puml](uml/seq_2_segmentation.puml), [uml/seq_3_revue.puml](uml/seq_3_revue.puml), [uml/seq_4_panne_ia.puml](uml/seq_4_panne_ia.puml) |
| Modèle de données | §6 + scripts Flyway [sql/](sql/) |
| Catalogue des API REST | §7 |
| Catalogue des événements | §8 |
| Architecture interne | §9 + [uml/architecture_interne.puml](uml/architecture_interne.puml) |
| Cohérence | §10 |

---

## 1. Processus métiers principaux (T2.1)

| Code | Processus | Déclencheur | Résultat | Acteurs / services |
|---|---|---|---|---|
| **P1** | Import et préparation d'un examen | L'opérateur dépose une image | Examen `IMPORTED`, image dans MinIO, événement `exam.imported` | Opérateur, exam-image-service, (segmentation-service si auto) |
| **P2** | Segmentation comparative U-Net / U-Net++ | Clic « Segmenter » ou événement `exam.imported` (auto) | Deux masques archivés + métriques, tâche de revue créée | Opérateur, segmentation-service, exam-image-service, ai-inference, mask-review-service |
| **P3** | Revue et validation humaine du masque | Tâche de revue `TODO` | Masque validé / corrigé / rejeté, historique, examen `VALIDATED` ou `REJECTED` | Radiologue, mask-review-service, segmentation-service, exam-image-service |
| P0 (hors plateforme) | Entraînement et publication d'un modèle | Nouvelle version du notebook | Fichiers TorchScript + `preprocessing.json` déployés dans ai-inference | Data scientist (notebook étape 1) |

## 2. Modélisation BPMN 2.0 (T2.2) et interventions des microservices (T2.3)

Les trois fichiers `.bpmn` contiennent un pool par processus et **une lane par acteur et par microservice** : la lane montre directement quel service intervient à quelle étape (T2.3). Ils s'ouvrent et s'exportent en SVG/PNG sur <https://demo.bpmn.io> (glisser-déposer le fichier).

### P1 — Import d'un examen

| Étape BPMN | Type | Lane / service |
|---|---|---|
| Déposer image + métadonnées fictives | User task | Opérateur (medvision-web) |
| Valider le fichier (MIME réel, taille, dimensions) | Service task | exam-image-service |
| Fichier valide ? | Passerelle exclusive | exam-image-service |
| Rejeter (400 + motif) | Fin (erreur) | exam-image-service |
| Calculer SHA-256, doublon ? | Passerelle exclusive | exam-image-service |
| Stocker l'image dans MinIO | Service task | exam-image-service |
| Enregistrer examen (statut IMPORTED) + outbox | Service task | exam-image-service |
| Publier `exam.imported` | Événement message (émission) | exam-image-service |
| Segmentation auto activée ? → démarrer P2 | Passerelle + tâche | segmentation-service |

### P2 — Segmentation comparative

| Étape BPMN | Type | Lane / service |
|---|---|---|
| Demander la segmentation (modèles U-Net, U-Net++) | User task | Opérateur |
| Créer le job (PENDING), vérifier l'examen (Feign) | Service task | segmentation-service → exam-image-service |
| Examen segmentable ? | Passerelle exclusive | segmentation-service |
| Publier `segmentation.requested` → statut SEGMENTING | Événement message | segmentation-service / exam-image-service |
| Prédire avec U-Net puis U-Net++ | Service task (boucle multi-instance) | ai-inference |
| ai-inference disponible ? | Passerelle exclusive | segmentation-service (disjoncteur) |
| Job FAILED + `segmentation.failed` | Fin (erreur) | segmentation-service |
| Stocker les masques, calculer surface / confiance / Dice vs référence / Dice inter-modèles | Service task | segmentation-service |
| Publier `segmentation.completed` | Événement message | segmentation-service |
| Créer la tâche de revue (priorité HAUTE si désaccord inter-modèles) | Service task | mask-review-service |
| Passer l'examen SEGMENTED puis IN_REVIEW | Service task | exam-image-service |

### P3 — Revue experte

| Étape BPMN | Type | Lane / service |
|---|---|---|
| Ouvrir la file de revue | User task | Radiologue |
| Prendre en charge la tâche (verrou) | Service task | mask-review-service |
| Charger les deux masques (Feign + URL présignées) | Service task | mask-review-service → segmentation-service |
| Comparer et statuer | User task | Radiologue |
| Décision ? (valider / corriger / rejeter) | Passerelle exclusive | Radiologue |
| Éditer le masque au pinceau et l'enregistrer | User task + service task | Radiologue, mask-review-service |
| Enregistrer la décision + audit | Service task | mask-review-service |
| Publier `review.completed` | Événement message | mask-review-service |
| Mettre à jour le statut de l'examen | Service task | exam-image-service |
| Mettre à jour les statistiques d'accord | Service task | segmentation-service |

## 3. Diagramme global des cas d'utilisation (T2.4)

Source : [uml/uc_global.puml](uml/uc_global.puml).

| ID | Cas d'utilisation | Acteur(s) | Microservice |
|---|---|---|---|
| UC1 | S'authentifier | Tous | Keycloak / gateway |
| UC2 | Importer un examen | Opérateur, Admin | exam-image |
| UC3 | Importer un lot BUSI avec masques de référence | Data scientist, Admin | exam-image |
| UC4 | Consulter / rechercher les examens | Tous | exam-image |
| UC5 | Lancer une segmentation comparative | Opérateur, Radiologue, Data scientist | segmentation |
| UC6 | Consulter les résultats de segmentation | Tous | segmentation |
| UC7 | Consulter le catalogue des modèles | Data scientist, Radiologue | segmentation (+ ai-inference) |
| UC8 | Consulter la file de revue | Radiologue | mask-review |
| UC9 | Prendre en charge une tâche de revue | Radiologue | mask-review |
| UC10 | Statuer sur un masque (valider / corriger / rejeter) | Radiologue | mask-review |
| UC11 | Corriger un masque (extension de UC10) | Radiologue | mask-review |
| UC12 | Consulter l'historique d'une revue | Radiologue, Data scientist, Admin | mask-review |
| UC13 | Consulter les statistiques d'accord humain / modèle | Data scientist, Admin | mask-review, segmentation |
| UC14 | Supprimer un examen | Admin | exam-image |
| UC15 | Gérer utilisateurs et rôles | Admin | Keycloak |
| UC16 | Superviser la plateforme | Admin | Grafana / Actuator |

Relations : UC2–UC14 `<<include>>` UC1 ; UC10 `<<include>>` UC9 ; UC11 `<<extend>>` UC10 (condition : masque imparfait) ; UC6 `<<include>>` UC4.

## 4. Cas d'utilisation par microservice (T2.5)

| Microservice | Cas d'utilisation | Fichier |
|---|---|---|
| exam-image-service | UC2, UC3, UC4, UC14 + mise à jour du statut (acteur système : RabbitMQ) | [uml/uc_exam_image.puml](uml/uc_exam_image.puml) |
| segmentation-service | UC5, UC6, UC7, relancer un job, segmentation automatique (système) | [uml/uc_segmentation.puml](uml/uc_segmentation.puml) |
| mask-review-service | UC8, UC9, UC10, UC11, UC12, UC13, création automatique de tâche (système) | [uml/uc_mask_review.puml](uml/uc_mask_review.puml) |

## 5. Descriptions textuelles des principaux cas d'utilisation (T2.6)

### UC2 — Importer un examen

| Rubrique | Description |
|---|---|
| Acteur principal | Opérateur d'imagerie |
| Préconditions | Opérateur authentifié avec le rôle `OPERATEUR` ou `ADMIN`. |
| Déclencheur | Clic sur « Nouvel examen ». |
| Scénario nominal | 1. L'opérateur choisit une image et saisit un code pseudonyme (`P-0001`), la date et, facultativement, la catégorie de référence. 2. Le front envoie `POST /api/exams` (multipart). 3. exam-image-service vérifie le JWT, le MIME réel (signature PNG/JPEG), la taille (≤ 10 Mo) et les dimensions (≥ 64 px). 4. Il calcule le SHA-256 et vérifie l'absence de doublon. 5. Il stocke l'image dans MinIO (`exam-images/{examId}.png`). 6. Il enregistre l'examen `IMPORTED` et un événement outbox dans la même transaction. 7. Il répond `201 Created` avec l'examen et l'en-tête `Location`. 8. Le relais outbox publie `exam.imported`. |
| Alternatives | A1 (étape 1) : segmentation automatique cochée → `autoSegment=true` dans l'événement, P2 démarre seul. |
| Exceptions | E1 : format invalide → `415`. E2 : fichier trop gros → `413`. E3 : doublon → `409` avec l'identifiant de l'examen existant. E4 : champ identifiant détecté (nom, CIN…) → `400`. E5 : MinIO indisponible → `503`, aucune ligne en base (rollback). |
| Postconditions | Examen persistant, image privée, événement publié au moins une fois. |
| Règles de gestion | RG1 aucune donnée identifiante ; RG2 une image par examen ; RG3 le code examen est généré (`EX-AAAA-NNNNNN`). |

### UC5 — Lancer une segmentation comparative

| Rubrique | Description |
|---|---|
| Acteur principal | Opérateur (ou Radiologue, Data scientist) |
| Préconditions | Examen au statut `IMPORTED`, `SEGMENTED` ou `VALIDATED` ; ai-inference démarré. |
| Scénario nominal | 1. L'acteur clique « Segmenter (U-Net + U-Net++) ». 2. `POST /api/predictions {examId, models:[UNET,UNETPP]}`. 3. segmentation-service crée un job `PENDING`, appelle `GET /internal/exams/{id}/image-location` (Feign). 4. Il publie `segmentation.requested` (statut `SEGMENTING`). 5. Pour chaque modèle, il lit l'image dans MinIO et appelle `POST ai-inference/predict?model=…`. 6. ai-inference applique le prétraitement figé et renvoie masque, probabilité moyenne et latence. 7. Le service stocke chaque masque dans MinIO, calcule la surface, le nombre de composantes, le Dice/IoU contre le masque de référence s'il existe et le **Dice inter-modèles**. 8. Job `COMPLETED`, réponse `201` avec les deux résultats. 9. Publication de `segmentation.completed`. |
| Alternatives | A1 : un seul modèle échoue → job `PARTIAL`, résultat disponible pour l'autre, revue quand même créée. A2 : déclenchement automatique par `exam.imported`. |
| Exceptions | E1 : examen inconnu → `404`. E2 : examen déjà en cours → `409`. E3 : ai-inference indisponible (disjoncteur ouvert ou délai 10 s dépassé) → job `FAILED`, `503`, événement `segmentation.failed`. |
| Postconditions | Résultats historisés avec `model_version`, seuil, latence. |
| Règles de gestion | RG4 le seuil de binarisation est celui du `preprocessing.json` (0,5) ; RG5 Dice inter-modèles < 0,70 ⇒ revue de priorité HAUTE. |

### UC10 — Statuer sur un masque (avec extension UC11 « Corriger »)

| Rubrique | Description |
|---|---|
| Acteur principal | Radiologue |
| Préconditions | Tâche `IN_PROGRESS` prise en charge par ce radiologue (UC9). |
| Scénario nominal | 1. L'interface affiche l'image avec les deux masques superposés (vert U-Net, orange U-Net++), leurs métriques et le Dice inter-modèles. 2. Le radiologue choisit le masque le plus juste et clique « Valider ». 3. `POST /api/reviews/{id}/decision {decision:VALIDATED, chosenModel:UNETPP, comment}`. 4. mask-review-service vérifie la propriété de la tâche et la version (verrou optimiste). 5. Il enregistre la décision, ajoute une entrée d'audit, ferme la tâche (`DONE`) et écrit l'événement outbox. 6. Réponse `200`. 7. `review.completed` met l'examen à `VALIDATED` et incrémente les statistiques du modèle choisi. |
| Extension UC11 | Au pas 2, le radiologue retouche le masque (pinceau / gomme) ; le front envoie le PNG corrigé en multipart avec `decision=CORRECTED` ; le masque est stocké dans `corrected-masks/`. |
| Alternatives | A1 : aucun masque acceptable → `REJECTED` + commentaire obligatoire ; examen `REJECTED`. |
| Exceptions | E1 : tâche prise par un autre → `409`. E2 : version obsolète → `409` « tâche modifiée ». E3 : masque corrigé de taille différente de l'image → `422`. |
| Postconditions | Décision immuable, historique complet, statistiques d'accord à jour. |

### UC3 — Importer un lot BUSI

| Rubrique | Description |
|---|---|
| Acteur principal | Data scientist |
| Scénario nominal | 1. Envoi d'une archive ZIP au format BUSI (`benign/`, `malignant/`, `normal/`, fichiers `*_mask*.png`) sur `POST /api/data/import`. 2. Le service fusionne les masques multiples d'une image, contrôle la cohérence (lésion ⇔ classe non normale, même règle que le notebook). 3. Il crée un examen par image avec `source=BUSI_IMPORT`, la catégorie et le masque de référence. 4. Réponse `202` avec un rapport (importés, ignorés, motifs). |
| Intérêt | Démontrer le calcul du Dice en ligne et l'accord humain/modèle sur des images du **jeu de test** du notebook uniquement (pas de fuite avec l'entraînement). |

## 6. Diagrammes de classes, entités et modèle de données (T2.7, T2.8, T2.11)

Les diagrammes de classes détaillés (attributs typés, énumérations, cardinalités) sont dans [uml/](uml/). Les schémas physiques prêts pour Flyway sont dans [sql/](sql/).

### 6.1 exam-image-service — `exam_db`

| Entité | Attributs principaux | Associations / cardinalités |
|---|---|---|
| `Exam` | `id: UUID`, `code: String` (unique), `pseudoPatientCode: String`, `referenceCategory: ReferenceCategory?`, `modality: Modality`, `acquisitionDate: LocalDate`, `status: ExamStatus`, `source: ExamSource`, `createdBy`, `createdAt`, `updatedAt`, `version` | 1 — 1 `ExamImage` ; 1 — 0..1 `ReferenceMask` ; 1 — 0..* `ExamStatusHistory` |
| `ExamImage` | `id`, `objectKey`, `contentType`, `width`, `height`, `sizeBytes`, `sha256` (unique), `uploadedAt` | * — 1 `Exam` (composition) |
| `ReferenceMask` | `id`, `objectKey`, `lesionRatio`, `componentCount`, `createdAt` | 0..1 — 1 `Exam` |
| `ExamStatusHistory` | `id`, `fromStatus`, `toStatus`, `reason`, `eventId`, `changedAt` | * — 1 `Exam` |
| Énumérations | `ExamStatus {IMPORTED, SEGMENTING, SEGMENTED, IN_REVIEW, VALIDATED, REJECTED}`, `ReferenceCategory {BENIGN, MALIGNANT, NORMAL}`, `ExamSource {UPLOAD, BUSI_IMPORT}`, `Modality {ULTRASOUND}` | |

### 6.2 segmentation-service — `segmentation_db`

| Entité | Attributs principaux | Associations / cardinalités |
|---|---|---|
| `SegmentationJob` | `id`, `examId` (référence logique, **pas de clé étrangère** inter-services), `requestedModels: Set<ModelName>`, `status: JobStatus`, `trigger: JobTrigger`, `requestedBy`, `interModelDice`, `errorCode`, `errorMessage`, `traceId`, `createdAt`, `startedAt`, `completedAt` | 1 — 0..* `SegmentationResult` |
| `SegmentationResult` | `id`, `modelName: ModelName`, `modelVersion`, `threshold`, `maskObjectKey`, `latencyMs`, `lesionAreaPx`, `lesionRatio`, `meanConfidence`, `componentCount`, `diceVsReference?`, `iouVsReference?`, `createdAt` | * — 1 `SegmentationJob` ; unique (`job`, `modelName`) |
| `ModelFeedbackStat` | `modelName`, `modelVersion` (clé composée), `validatedCount`, `correctedCount`, `rejectedCount`, `updatedAt` | — |
| Énumérations | `JobStatus {PENDING, RUNNING, COMPLETED, PARTIAL, FAILED}`, `JobTrigger {MANUAL, AUTO}`, `ModelName {UNET, UNETPP}` | |

### 6.3 mask-review-service — `review_db`

| Entité | Attributs principaux | Associations / cardinalités |
|---|---|---|
| `ReviewTask` | `id`, `examId`, `jobId` (unique), `status: TaskStatus`, `priority: Priority`, `interModelDice`, `assignedTo`, `createdAt`, `claimedAt`, `closedAt`, `version` | 1 — 0..1 `ReviewDecision` ; 1 — 1..* `ReviewAuditEntry` |
| `ReviewDecision` | `id`, `decision: DecisionType`, `chosenModel: ModelName?`, `chosenResultId?`, `correctedMaskObjectKey?`, `comment`, `reviewer`, `decidedAt` | 0..1 — 1 `ReviewTask` |
| `ReviewAuditEntry` | `id`, `action: AuditAction`, `actor`, `details: JSON`, `at` | * — 1 `ReviewTask` (journal immuable, insert-only) |
| Énumérations | `TaskStatus {TODO, IN_PROGRESS, DONE}`, `Priority {NORMAL, HIGH}`, `DecisionType {VALIDATED, CORRECTED, REJECTED}`, `AuditAction {CREATED, CLAIMED, RELEASED, DECIDED}` | |

### 6.4 Tables techniques communes

`outbox_event(id, aggregate_type, aggregate_id, event_type, routing_key, payload JSONB, created_at, published_at)` et `processed_event(event_id, consumer, processed_at)` existent dans chaque base (pattern *transactional outbox* + idempotence).

## 7. Catalogue des API REST (T2.12)

Conventions : préfixe `/api`, JSON UTF-8, identifiants UUID, pagination `?page=0&size=20&sort=createdAt,desc`, dates ISO-8601 UTC, erreurs au format **RFC 7807** :

```json
{ "type": "https://medvision/errors/duplicate-image", "title": "Image déjà importée",
  "status": 409, "detail": "Cette image correspond à l'examen EX-2026-000042",
  "instance": "/api/exams", "traceId": "4bf92f3577b34da6", "errors": [] }
```

Codes transverses : `400` validation DTO, `401` jeton absent/expiré, `403` rôle insuffisant, `404` ressource absente, `409` conflit d'état, `413` trop volumineux, `415` type non supporté, `422` règle métier, `503` dépendance indisponible.

### 7.1 exam-image-service

| Méthode | Endpoint | Rôles | Entrée (DTO) | Sortie | Codes |
|---|---|---|---|---|---|
| POST | `/api/exams` | OPERATEUR, RADIOLOGUE, ADMIN | multipart : `file` + `metadata` (`ExamCreateRequest`) | `ExamResponse` | 201, 400, 409, 413, 415 |
| POST | `/api/data/import` | DATA_SCIENTIST, ADMIN | multipart : `archive` (ZIP BUSI) | `ImportReport` | 202, 400, 413 |
| GET | `/api/exams` | tous | `status`, `category`, `page`, `size` | `Page<ExamSummary>` | 200 |
| GET | `/api/exams/{id}` | tous | — | `ExamResponse` | 200, 404 |
| GET | `/api/exams/{id}/image-url` | tous | — | `PresignedUrlResponse` | 200, 404 |
| GET | `/api/exams/{id}/reference-mask-url` | tous | — | `PresignedUrlResponse` | 200, 404 |
| GET | `/api/exams/{id}/history` | tous | — | `List<StatusChange>` | 200, 404 |
| DELETE | `/api/exams/{id}` | ADMIN | — | — | 204, 404, 409 (revue en cours) |
| GET | `/api/observations/{id}` | tous | — | alias de `/api/exams/{id}` (contrat commun de l'énoncé) | 200, 404 |
| GET | `/internal/exams/{id}/image-location` | réseau interne | — | `ImageLocation {bucket, objectKey, width, height, referenceMaskKey?}` | 200, 404 |

DTO :

```json
// ExamCreateRequest
{ "pseudoPatientCode": "P-0042", "acquisitionDate": "2026-11-20",
  "referenceCategory": "BENIGN", "autoSegment": true }
// ExamResponse
{ "id": "3f6c…", "code": "EX-2026-000042", "pseudoPatientCode": "P-0042",
  "referenceCategory": "BENIGN", "status": "IMPORTED", "source": "UPLOAD",
  "image": { "width": 562, "height": 471, "contentType": "image/png", "sizeBytes": 183240 },
  "hasReferenceMask": false, "createdBy": "operateur1", "createdAt": "2026-12-01T10:15:00Z" }
// PresignedUrlResponse
{ "url": "http://minio:9000/exam-images/3f6c….png?X-Amz-…", "expiresAt": "2026-12-01T10:20:00Z" }
// ImportReport
{ "imported": 78, "skipped": 2, "errors": [ { "file": "benign (12).png", "reason": "masque vide" } ] }
```

Validation : `pseudoPatientCode` `@Pattern("^P-\\d{4,6}$")`, `acquisitionDate` `@PastOrPresent`, `referenceCategory` facultatif.

### 7.2 segmentation-service

| Méthode | Endpoint | Rôles | Entrée | Sortie | Codes |
|---|---|---|---|---|---|
| POST | `/api/predictions` | OPERATEUR, RADIOLOGUE, DATA_SCIENTIST, ADMIN | `PredictionRequest` | `PredictionResponse` | 201, 400, 404, 409, 503 |
| GET | `/api/predictions/{id}` | tous | — | `PredictionResponse` | 200, 404 |
| GET | `/api/predictions` | tous | `examId`, `status`, page | `Page<PredictionSummary>` | 200 |
| GET | `/api/predictions/{id}/masks/{model}/url` | tous | `model ∈ {UNET, UNETPP}` | `PresignedUrlResponse` | 200, 404 |
| POST | `/api/predictions/{id}/retry` | OPERATEUR, ADMIN | — | `PredictionResponse` | 201, 409 (job non FAILED), 503 |
| GET | `/api/models` | tous | — | `List<ModelInfo>` (depuis ai-inference, cache 60 s) | 200, 503 |
| GET | `/api/models/stats` | RADIOLOGUE, DATA_SCIENTIST, ADMIN | — | `List<ModelFeedbackStat>` | 200 |

```json
// PredictionRequest
{ "examId": "3f6c…", "models": ["UNET", "UNETPP"] }
// PredictionResponse
{ "id": "a91e…", "examId": "3f6c…", "status": "COMPLETED", "interModelDice": 0.83,
  "results": [
    { "model": "UNET", "modelVersion": "unet-20261201", "threshold": 0.5, "latencyMs": 14.2,
      "lesionRatio": 0.071, "meanConfidence": 0.91, "componentCount": 1,
      "diceVsReference": 0.78, "iouVsReference": 0.64 },
    { "model": "UNETPP", "modelVersion": "unetpp-20261201", "threshold": 0.5, "latencyMs": 27.9,
      "lesionRatio": 0.075, "meanConfidence": 0.93, "componentCount": 1,
      "diceVsReference": 0.81, "iouVsReference": 0.68 } ],
  "createdAt": "2026-12-01T10:16:02Z", "completedAt": "2026-12-01T10:16:02Z" }
// ModelInfo
{ "name": "UNETPP", "version": "unetpp-20261201", "inputSize": 128, "threshold": 0.5,
  "diceTest": 0.70, "iouTest": 0.60, "latencyMsCpu": 28.0, "paramsM": 0.55 }
```

### 7.3 mask-review-service

| Méthode | Endpoint | Rôles | Entrée | Sortie | Codes |
|---|---|---|---|---|---|
| GET | `/api/reviews` | RADIOLOGUE, ADMIN | `status`, `priority`, page | `Page<ReviewTaskSummary>` | 200 |
| GET | `/api/reviews/{id}` | RADIOLOGUE, DATA_SCIENTIST, ADMIN | — | `ReviewTaskDetail` (inclut résultats et URL des masques) | 200, 404 |
| POST | `/api/reviews/{id}/claim` | RADIOLOGUE | — | `ReviewTaskDetail` | 200, 404, 409 |
| POST | `/api/reviews/{id}/release` | RADIOLOGUE | — | `ReviewTaskDetail` | 200, 403, 409 |
| POST | `/api/reviews/{id}/decision` | RADIOLOGUE | multipart : `decision` (`DecisionRequest`) + `correctedMask?` (PNG) | `ReviewDecisionResponse` | 200, 400, 403, 409, 422 |
| GET | `/api/reviews/{id}/history` | RADIOLOGUE, DATA_SCIENTIST, ADMIN | — | `List<AuditEntryDto>` | 200, 404 |
| GET | `/api/reviews/stats` | RADIOLOGUE, DATA_SCIENTIST, ADMIN | `from`, `to` | `ReviewStats` | 200 |

```json
// DecisionRequest
{ "decision": "CORRECTED", "chosenModel": "UNETPP", "comment": "Bord inférieur sous-segmenté", "version": 3 }
// ReviewStats
{ "total": 40, "validated": 27, "corrected": 10, "rejected": 3,
  "byModel": { "UNET": { "chosen": 12 }, "UNETPP": { "chosen": 25 } }, "meanTimeToDecisionMin": 2.4 }
```

### 7.4 ai-inference (interne, FastAPI)

| Méthode | Endpoint | Entrée | Sortie | Codes |
|---|---|---|---|---|
| GET | `/health` | — | `{status, models_loaded}` | 200, 503 |
| GET | `/models` | — | contenu de `preprocessing.json` (modèles, versions, métriques) | 200 |
| POST | `/predict?model=unet\|unetpp` | multipart `file`, en-tête `X-API-Key` | `{model, version, threshold, mask_png_base64, mean_prob, lesion_ratio, latency_ms}` | 200, 400, 401, 415, 422 |
| GET | `/metrics` | — | format Prometheus | 200 |

## 8. Catalogue des événements métiers (T2.13)

Broker : **RabbitMQ**, exchange `medvision.events` (topic, durable), dead-letter exchange `medvision.dlx`. Enveloppe commune (versionnée) :

```json
{ "eventId": "uuid", "eventType": "segmentation.completed", "version": 1,
  "occurredAt": "2026-12-01T10:16:02Z", "producer": "segmentation-service",
  "traceId": "4bf92f3577b34da6", "payload": { } }
```

| Événement (routing key) | Producteur | Files consommatrices | Payload | Idempotence / remarques |
|---|---|---|---|---|
| `exam.imported` | exam-image | `segmentation.exam-imported.q` | `examId, code, imageObjectKey, hasReferenceMask, autoSegment, importedBy` | ignoré si `autoSegment=false` |
| `segmentation.requested` | segmentation | `exam.status.q` | `jobId, examId, models[], requestedBy` | transition IMPORTED/SEGMENTED → SEGMENTING |
| `segmentation.completed` | segmentation | `review.segmentation-completed.q`, `exam.status.q` | `jobId, examId, status (COMPLETED/PARTIAL), interModelDice, results[{resultId, model, modelVersion, maskObjectKey, lesionRatio, meanConfidence, latencyMs, diceVsReference?}]` | une tâche de revue unique par `jobId` (contrainte unique) |
| `segmentation.failed` | segmentation | `exam.status.q` | `jobId, examId, errorCode, errorMessage` | statut d'examen restauré |
| `review.completed` | mask-review | `exam.status.q`, `segmentation.review-completed.q` | `taskId, jobId, examId, decision, chosenModel?, chosenResultId?, correctedMaskObjectKey?, reviewer, decidedAt` | statistiques incrémentées une seule fois par `eventId` |

Politique : 3 tentatives (1 s, 2 s, 4 s) puis `*.dlq` ; `processed_event(event_id)` garantit l'idempotence ; aucun binaire dans les messages.

**Décision d'implémentation (ordre des événements).** Tous les événements qui modifient le statut d'un examen (`segmentation.requested/completed/failed`, `review.completed`) arrivent dans **une seule file** `exam.status.q`, consommée par un seul consommateur : RabbitMQ conserve l'ordre de publication, ce qui évite qu'un `completed` soit traité avant le `requested` correspondant (deux files séparées le permettaient). Validé par le test de bout en bout (historique IMPORTED → SEGMENTING → SEGMENTED → IN_REVIEW → VALIDATED).

## 9. Architecture interne de chaque microservice (T2.14)

Architecture en couches identique pour les trois services (diagramme : [uml/architecture_interne.puml](uml/architecture_interne.puml)) :

```
com.medvision.<service>
├── web/            @RestController, @RestControllerAdvice (ProblemDetail RFC 7807)
├── dto/            records Java immuables + Bean Validation (@NotNull, @Pattern…)
├── mapper/         MapStruct : Entity ⇄ DTO (aucune entité exposée hors du service)
├── service/        interfaces + implémentations @Service @Transactional (règles métier, machine à états)
├── repository/     Spring Data JPA (requêtes dérivées, @Query, pagination)
├── entity/         @Entity JPA, enums, @Version (verrou optimiste)
├── messaging/      OutboxEventWriter, OutboxRelay (@Scheduled), @RabbitListener consumers
├── client/         @FeignClient / RestClient (+ @CircuitBreaker), StorageClient (MinIO)
└── config/         SecurityConfig, RabbitConfig, MinioConfig, OpenApiConfig, Resilience4j
```

| Couche | exam-image-service | segmentation-service | mask-review-service |
|---|---|---|---|
| Controller | `ExamController`, `DataImportController`, `InternalExamController` | `PredictionController`, `ModelController` | `ReviewController` |
| Service | `ExamService`, `ImageValidationService`, `BusiImportService`, `ExamStatusService` | `SegmentationService`, `MaskMetricsService` (Dice, IoU, surface), `ModelCatalogService`, `FeedbackStatService` | `ReviewService`, `ReviewStatsService`, `AuditService` |
| Repository | `ExamRepository`, `ExamImageRepository`, `ReferenceMaskRepository`, `ExamStatusHistoryRepository` | `SegmentationJobRepository`, `SegmentationResultRepository`, `ModelFeedbackStatRepository` | `ReviewTaskRepository`, `ReviewDecisionRepository`, `ReviewAuditEntryRepository` |
| Entity | `Exam`, `ExamImage`, `ReferenceMask`, `ExamStatusHistory` | `SegmentationJob`, `SegmentationResult`, `ModelFeedbackStat` | `ReviewTask`, `ReviewDecision`, `ReviewAuditEntry` |
| DTO | `ExamCreateRequest`, `ExamResponse`, `ExamSummary`, `PresignedUrlResponse`, `ImportReport`, `ImageLocation` | `PredictionRequest`, `PredictionResponse`, `ResultDto`, `ModelInfo`, `AiPredictResponse` | `ReviewTaskSummary`, `ReviewTaskDetail`, `DecisionRequest`, `ReviewDecisionResponse`, `AuditEntryDto`, `ReviewStats` |
| Mapper | `ExamMapper` | `PredictionMapper` | `ReviewMapper` |
| Messaging | `SegmentationEventsListener`, `ReviewEventsListener` | `ExamImportedListener`, `ReviewCompletedListener` | `SegmentationCompletedListener` |
| Client | `MinioStorageClient` | `ExamClient` (Feign), `AiInferenceClient` (RestClient + CB), `MinioStorageClient` | `SegmentationClient` (Feign), `MinioStorageClient` |

## 10. Vérification de cohérence (T2.15)

### 10.1 Matrice de traçabilité

| UC | Processus BPMN | Microservice | Endpoint | Événement | Entités | Séquence |
|---|---|---|---|---|---|---|
| UC2 | P1 | exam-image | `POST /api/exams` | `exam.imported` | Exam, ExamImage | SD1 |
| UC3 | P1 (variante lot) | exam-image | `POST /api/data/import` | `exam.imported` ×n | Exam, ReferenceMask | SD1 |
| UC5 | P2 | segmentation (+ exam-image, ai-inference) | `POST /api/predictions` | `segmentation.requested/completed/failed` | SegmentationJob, SegmentationResult | SD2, SD4 |
| UC6 | P2 | segmentation | `GET /api/predictions/{id}` | — | SegmentationResult | SD2 |
| UC8/UC9 | P3 | mask-review | `GET /api/reviews`, `POST …/claim` | — | ReviewTask, ReviewAuditEntry | SD3 |
| UC10/UC11 | P3 | mask-review (+ segmentation, exam-image) | `POST …/decision` | `review.completed` | ReviewDecision, ReviewAuditEntry | SD3 |
| UC12 | P3 | mask-review | `GET …/history` | — | ReviewAuditEntry | — |
| UC13 | P3 | mask-review, segmentation | `GET /api/reviews/stats`, `GET /api/models/stats` | — | ModelFeedbackStat | — |

### 10.2 Contrôles effectués

- [x] Chaque microservice du Sprint 1 apparaît dans au moins une lane BPMN, un cas d'utilisation et un diagramme de séquence.
- [x] Chaque endpoint du catalogue est déclenché par un cas d'utilisation ; chaque événement a au moins un producteur et un consommateur réel.
- [x] Aucune entité n'est partagée entre deux services ; les références inter-services sont des UUID logiques (`examId`, `jobId`).
- [x] Les transitions de `ExamStatus` sont toutes provoquées par un endpoint ou un événement du catalogue.
- [x] Les rôles du catalogue d'API correspondent à la matrice des droits du Sprint 1 (§11).
- [x] Les contrats `POST /api/data/import`, `POST /api/predictions`, `GET /api/predictions/{id}`, `GET /api/observations/{id}` imposés par l'énoncé 3.7.7 existent.
- [x] Le prétraitement d'`ai-inference` (`preprocessing.json`) est produit par le notebook : cohérence DL ⇄ JEE.
