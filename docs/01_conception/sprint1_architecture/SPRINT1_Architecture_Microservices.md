# Sprint 1 — Architecture microservices de MedVision Smart (SAI-3)

> Projet : **MedVision Smart — Segmentation biomédicale intelligente** (catalogue LACHGAR / OUDGHIRI, sujet SAI-3, groupe G3, fiche 3.7).
> Objectif du sprint : proposer une architecture microservices complète, cohérente et adaptée au besoin, **avant** tout développement.
> Durée : 3 jours. Ce document couvre les tâches **T1.1 à T1.14** et les cinq livrables demandés.

| Livrable demandé | Où le trouver |
|---|---|
| Diagramme d'architecture microservices globale | §13 + [diagrammes/architecture_globale.puml](diagrammes/architecture_globale.puml) + [diagrammes/deploiement.puml](diagrammes/deploiement.puml) |
| Fiche descriptive de chaque microservice | §5 |
| Matrice des communications interservices | §8 et §9 |
| Tableau des technologies et des bases de données | §6 et §7 |
| Rapport de justification des choix architecturaux | §14 |

---

## 1. Besoins (T1.1)

### 1.1 Contexte

Un service d'imagerie veut délimiter automatiquement les lésions sur des échographies mammaires, puis faire **contrôler chaque masque par un expert humain**. Deux réseaux sont comparés : **U-Net** (modèle de référence) et **U-Net++** (architecture avancée imposée). Ils sont entraînés hors ligne sur le dataset public **BUSI** (notebook de l'étape 1). La plateforme ne pose **aucun diagnostic** : elle a une visée pédagogique (énoncé §3.7.8) et ne stocke **aucune donnée identifiante**.

### 1.2 Besoins fonctionnels

| ID | Besoin fonctionnel | Priorité |
|---|---|---|
| BF1 | Importer une image échographique (PNG/JPEG) avec des métadonnées **fictives** (code pseudonyme, date, catégorie de référence BUSI facultative). | Must |
| BF2 | Importer un lot BUSI (images + masques de référence) pour la démonstration et l'évaluation (`POST /api/data/import`). | Should |
| BF3 | Consulter la liste et le détail des examens, filtrer par statut. | Must |
| BF4 | Lancer une segmentation **comparative** : un même examen est segmenté par U-Net **et** U-Net++. | Must |
| BF5 | Afficher les deux masques superposés à l'image, avec latence, surface de lésion, confiance moyenne et, si un masque de référence existe, Dice et IoU. | Must |
| BF6 | Créer automatiquement une tâche de revue dès qu'une segmentation est terminée. | Must |
| BF7 | Permettre à un radiologue de **valider** un des masques, de le **corriger** (édition au pinceau) ou de le **rejeter**, avec commentaire. | Must |
| BF8 | Conserver l'**historique** complet des décisions (qui, quand, quoi, quel modèle). | Must |
| BF9 | Consulter le catalogue des modèles (nom, version, métriques de test, latence). | Should |
| BF10 | Calculer des statistiques d'accord humain/modèle (taux de validation par modèle, taux de correction). | Could |
| BF11 | Gérer utilisateurs et rôles (déléguée à Keycloak). | Must |

### 1.3 Besoins non fonctionnels

| ID | Catégorie | Exigence mesurable |
|---|---|---|
| BNF1 | Sécurité | Authentification OIDC obligatoire ; autorisation par rôle sur chaque endpoint ; images jamais publiques (URL présignées ≤ 5 min). |
| BNF2 | Confidentialité | Aucune donnée identifiante ; seules des métadonnées fictives sont acceptées (validation côté DTO). |
| BNF3 | Performance | Segmentation des deux modèles < 2 s par image sur CPU (mesuré : ≈ 10–60 ms d'inférence par modèle à 128 px). Consultation < 300 ms (p95). |
| BNF4 | Disponibilité / résilience | Une panne de `ai-inference` ne bloque pas l'import ni la revue : disjoncteur, statut `FAILED` explicite, relance possible. |
| BNF5 | Traçabilité | Chaque prédiction historise `model_name`, `model_version`, seuil, latence, horodatage ; un `traceId` suit la requête de bout en bout. |
| BNF6 | Reproductibilité | Le prétraitement d'inférence est **identique** à l'entraînement (fichier `preprocessing.json` exporté par le notebook). |
| BNF7 | Observabilité | Métriques Prometheus, tableaux Grafana, traces distribuées Zipkin, logs corrélés par `traceId`. |
| BNF8 | Portabilité | Démarrage complet par `docker compose up` ; aucune dépendance au poste. |
| BNF9 | Maintenabilité | Une base par service, contrats REST documentés (OpenAPI/springdoc), événements versionnés, couverture de tests ≥ 70 % sur la couche service. |
| BNF10 | Évolutivité | Ajout d'un troisième modèle sans modifier les services Java (catalogue fourni par `ai-inference`). |

---

## 2. Acteurs (T1.2)

| Acteur | Type | Rôle Keycloak | Objectifs |
|---|---|---|---|
| Opérateur d'imagerie | Principal humain | `OPERATEUR` | Importer des examens, lancer les segmentations, consulter les résultats. |
| Radiologue (expert) | Principal humain | `RADIOLOGUE` | Comparer les masques, valider / corriger / rejeter, consulter l'historique. |
| Data scientist | Principal humain | `DATA_SCIENTIST` | Importer un lot BUSI, consulter modèles et statistiques d'accord humain/modèle. |
| Administrateur | Principal humain | `ADMIN` | Gérer comptes et rôles, superviser la plateforme, supprimer des examens. |
| Service `ai-inference` | Secondaire système | — (clé d'API interne) | Fournir les masques U-Net et U-Net++. |
| Keycloak | Secondaire système | — | Authentifier et émettre les jetons JWT. |

---

## 3. Domaines métiers et responsabilités (T1.3)

Découpage selon le **Domain-Driven Design** : un *bounded context* par capacité métier, avec son propre vocabulaire.

| Domaine (bounded context) | Responsabilité | Langage propre | Type |
|---|---|---|---|
| **Gestion des examens** | Cycle de vie d'un examen et de son image, stockage, accès sécurisé, masque de référence. | Examen, image, masque de référence, statut d'examen | Cœur (support) |
| **Segmentation** | Orchestration de l'inférence, comparaison des modèles, archivage des masques et métriques. | Demande de prédiction, job, résultat, version de modèle | **Cœur** |
| **Revue experte** | Contrôle humain : file de revue, décision, correction, historique, accord humain/modèle. | Tâche de revue, décision, masque corrigé, réviseur | **Cœur** |
| **Inférence IA** | Exécution des réseaux entraînés avec le prétraitement figé. | Modèle, prétraitement, probabilité, seuil | Générique (technique) |
| **Identité et accès** | Comptes, rôles, jetons. | Utilisateur, rôle, jeton | Générique (acheté : Keycloak) |

Cycle de vie d'un examen (machine à états, propriété du domaine *Gestion des examens*) :

```
IMPORTED ──(segmentation demandée)──▶ SEGMENTING ──(segmentation.completed)──▶ SEGMENTED ──(tâche créée)──▶ IN_REVIEW
    ▲                                       │                                                         │
    └──────────(segmentation.failed)────────┘                          (review.completed) ──▶ VALIDATED | REJECTED
```

---

## 4. Décomposition en microservices (T1.4)

Règle appliquée (catalogue, annexe D.2) : *un microservice = une responsabilité métier réelle*, pas une classe Java. L'énoncé SmartAI (A2.2) demande **2 ou 3 microservices métier + un service FastAPI `ai-inference`**. On retient donc **3 services métier** (ceux de la fiche 3.7.7) et **3 services d'infrastructure Spring Cloud** demandés par le Sprint 1 (T1.10).

| # | Microservice | Catégorie | Domaine | Port |
|---|---|---|---|---|
| 1 | `exam-image-service` | Métier (Spring Boot) | Gestion des examens | 8081 |
| 2 | `segmentation-service` | Métier (Spring Boot) | Segmentation | 8082 |
| 3 | `mask-review-service` | Métier (Spring Boot) | Revue experte | 8083 |
| 4 | `ai-inference` | IA (Python FastAPI) | Inférence IA | 8000 |
| 5 | `api-gateway` | Infrastructure (Spring Cloud Gateway) | Transverse | 8080 |
| 6 | `discovery-service` | Infrastructure (Eureka) | Transverse | 8761 |
| 7 | `config-service` | Infrastructure (Spring Cloud Config) | Transverse | 8888 |
| — | `medvision-web` | Front-end (React + TypeScript) | Présentation | 5173 |
| — | Keycloak, PostgreSQL, MinIO, RabbitMQ, Zipkin, Prometheus, Grafana | Composants externes | — | voir §6 |

**Critères d'indépendance vérifiés** : chaque service métier a sa base, son modèle, son cycle de déploiement ; aucune table n'est partagée ; un service peut tomber sans corrompre les données des autres.

---

## 5. Fiches descriptives des microservices (T1.5)

### 5.1 `exam-image-service`

| Rubrique | Contenu |
|---|---|
| Mission | Gérer les examens et leurs images (fiche 3.7.7 : « gère images et métadonnées fictives ; stockage et consultation »). |
| Responsabilités | Upload et validation (MIME réel par signature, taille ≤ 10 Mo, dimensions, empreinte SHA-256 anti-doublon) ; stockage MinIO ; métadonnées en base ; URL présignées ; import de lot BUSI avec masques de référence ; machine à états de l'examen pilotée par les événements. |
| Données possédées | `exam`, `exam_image`, `reference_mask`, `exam_status_history`, `outbox_event`, `processed_event` |
| API exposée | `POST /api/exams`, `POST /api/data/import`, `GET /api/exams`, `GET /api/exams/{id}`, `GET /api/exams/{id}/image-url`, `GET /api/exams/{id}/reference-mask-url`, `DELETE /api/exams/{id}`, interne : `GET /internal/exams/{id}/image-location` |
| Événements publiés | `exam.imported` |
| Événements consommés | `segmentation.requested`, `segmentation.completed`, `segmentation.failed`, `review.completed` (mise à jour du statut) |
| Dépendances | PostgreSQL `exam_db`, MinIO bucket `exam-images`, RabbitMQ |
| Ne fait pas | Aucune inférence, aucune décision de revue. |

### 5.2 `segmentation-service`

| Rubrique | Contenu |
|---|---|
| Mission | « Lance les tâches d'inférence pour U-Net et U-Net++, enregistre les masques et métriques » (fiche 3.7.7). |
| Responsabilités | Créer un job de segmentation ; vérifier l'examen (Feign → `exam-image-service`) ; appeler `ai-inference` pour chaque modèle demandé (disjoncteur + délai) ; stocker les masques dans MinIO ; calculer surface, confiance moyenne, Dice/IoU si référence ; historiser `model_version` ; publier les résultats ; exposer le catalogue de modèles. |
| Données possédées | `segmentation_job`, `segmentation_result`, `model_feedback_stat`, `outbox_event`, `processed_event` |
| API exposée | `POST /api/predictions`, `GET /api/predictions/{id}`, `GET /api/predictions?examId=`, `GET /api/predictions/{id}/masks/{model}/url`, `POST /api/predictions/{id}/retry`, `GET /api/models` |
| Événements publiés | `segmentation.requested`, `segmentation.completed`, `segmentation.failed` |
| Événements consommés | `exam.imported` (segmentation automatique si l'option est activée), `review.completed` (statistiques d'accord par modèle) |
| Dépendances | PostgreSQL `segmentation_db`, MinIO bucket `masks`, `ai-inference` (REST), `exam-image-service` (Feign), RabbitMQ |

### 5.3 `mask-review-service`

| Rubrique | Contenu |
|---|---|
| Mission | « Visualise et compare les masques, permet corrections et validation par un humain, avec historique » (fiche 3.7.7). |
| Responsabilités | Créer une tâche de revue à la réception de `segmentation.completed` ; file de travail par statut ; prise en charge (verrouillage) par un radiologue ; décision `VALIDATED` / `CORRECTED` / `REJECTED` ; dépôt du masque corrigé (MinIO) ; journal d'audit immuable ; statistiques d'accord. |
| Données possédées | `review_task`, `review_decision`, `review_audit_entry`, `outbox_event`, `processed_event` |
| API exposée | `GET /api/reviews`, `GET /api/reviews/{id}`, `POST /api/reviews/{id}/claim`, `POST /api/reviews/{id}/decision`, `GET /api/reviews/{id}/history`, `GET /api/reviews/stats` |
| Événements publiés | `review.completed` |
| Événements consommés | `segmentation.completed` |
| Dépendances | PostgreSQL `review_db`, MinIO bucket `corrected-masks`, `segmentation-service` (Feign, lecture des résultats), RabbitMQ |

### 5.4 `ai-inference` (Python)

| Rubrique | Contenu |
|---|---|
| Mission | « Charge U-Net et U-Net++, prétraite l'image et renvoie les masques binaires » (fiche 3.7.7). |
| Responsabilités | Charger au démarrage les modèles TorchScript et `preprocessing.json` exportés par le notebook ; appliquer **exactement** le prétraitement d'entraînement (RGB, redimensionnement bilinéaire 128 × 128, `/255`) ; renvoyer masque PNG, probabilité moyenne, surface, latence ; exposer `/models`, `/health`, `/metrics`. Sans état. |
| Données | Aucune base. Poids des modèles en lecture seule (volume Docker). |
| API | `GET /health`, `GET /models`, `POST /predict?model=unet|unetpp` (multipart), `GET /metrics` |
| Sécurité | Réseau Docker interne uniquement (non routé par la gateway) + en-tête `X-API-Key`. |

### 5.5 Services d'infrastructure

| Service | Responsabilité |
|---|---|
| `api-gateway` | Point d'entrée unique ; routage `lb://` via Eureka ; validation JWT (resource server) ; CORS ; limitation de débit (Redis, facultatif) ; propagation du `traceId`. |
| `discovery-service` | Registre Eureka : enregistrement et découverte dynamique des instances. |
| `config-service` | Configuration centralisée (profils `dev`, `docker`) : URLs, seuils, timeouts du disjoncteur, secrets injectés par variables d'environnement. |

---

## 6. Technologies par microservice (T1.6)

| Composant | Langage / framework | Bibliothèques clés |
|---|---|---|
| `exam-image-service` | Java 21, Spring Boot 3.5 | Spring Web, Data JPA, Validation, Security (OAuth2 Resource Server), Spring AMQP, MinIO Java SDK, Flyway, MapStruct, Lombok, springdoc-openapi, Actuator, Micrometer (Prometheus + Tracing OTel), Eureka Client, Config Client, Testcontainers |
| `segmentation-service` | Java 21, Spring Boot 3.5 | idem + **Spring Cloud OpenFeign**, **RestClient** (multipart vers ai-inference), **Resilience4j** (CircuitBreaker, Retry, TimeLimiter), ImageIO (calcul Dice/IoU) |
| `mask-review-service` | Java 21, Spring Boot 3.5 | idem + OpenFeign, Resilience4j |
| `ai-inference` | Python 3.11, FastAPI | PyTorch (TorchScript), Pillow, NumPy, Uvicorn, prometheus-fastapi-instrumentator, OpenTelemetry, pytest |
| `api-gateway` | Spring Cloud Gateway (WebFlux) | OAuth2 Resource Server, Eureka Client, Redis Rate Limiter (option) |
| `discovery-service` | Spring Cloud Netflix Eureka Server | — |
| `config-service` | Spring Cloud Config Server | backend `native` (dossier `config-repo/`) |
| `medvision-web` | React 18 + TypeScript + Vite | keycloak-js, React Router, TanStack Query, Axios, Konva (superposition et édition des masques), Recharts |
| Identité | Keycloak 26 | realm `medvision`, client public `medvision-web` (PKCE) |
| Build / CI | Maven, Docker, GitHub Actions | JaCoCo, Trivy (scan d'images), OWASP Dependency-Check |

Versions alignées : **Spring Boot 3.5.x ↔ Spring Cloud 2025.0.x**. Le JDK 25 installé sur le poste compile aussi en cible Java 21.

---

## 7. Base de données de chaque microservice (T1.7)

Principe **Database per Service** : une base logique par service, aucun accès croisé aux tables.

| Service | SGBD | Base / stockage | Justification |
|---|---|---|---|
| `exam-image-service` | PostgreSQL 16 | `exam_db` + MinIO bucket `exam-images` (+ `reference-masks`) | Données relationnelles fortement structurées (examen ↔ image ↔ statuts) ; les binaires vont dans un stockage objet, jamais en BLOB. |
| `segmentation-service` | PostgreSQL 16 | `segmentation_db` + MinIO bucket `masks` | Jobs et résultats relationnels, requêtes analytiques (latence moyenne, Dice par modèle) ; `JSONB` pour les hyperparamètres. |
| `mask-review-service` | PostgreSQL 16 | `review_db` + MinIO bucket `corrected-masks` | Transactions ACID indispensables pour le verrouillage d'une tâche (`@Version`, verrou optimiste) et l'audit immuable. |
| `ai-inference` | — | Volume en lecture seule `models/` | Service sans état. |
| Keycloak | PostgreSQL 16 | `keycloak_db` | Persistance des comptes. |

Pour le MVP, **une seule instance PostgreSQL** héberge les quatre bases (séparation logique, utilisateurs distincts avec droits limités à leur base) : c'est explicitement autorisé par le catalogue (« chaque service possède son schéma ou sa base logique »). En production, chaque base peut être déplacée sur sa propre instance sans changer le code.

---

## 8. Communications synchrones (T1.8)

| Appelant → Appelé | Protocole / client | Usage | Protection |
|---|---|---|---|
| Front → `api-gateway` | HTTPS REST + JWT | Toutes les actions utilisateur | Keycloak OIDC, CORS |
| `api-gateway` → services métier | REST, `lb://` (Eureka) | Routage | Relais du jeton |
| `segmentation-service` → `exam-image-service` | **OpenFeign** | Vérifier l'examen, obtenir l'emplacement interne de l'image | Résilience4j CB + Retry (GET idempotent), relais du JWT |
| `segmentation-service` → `ai-inference` | **RestClient** multipart | `POST /predict` par modèle | CB + TimeLimiter 10 s + bulkhead sémaphore (4 appels, attente 10 s) ; pas de retry automatique (coûteux) |
| `mask-review-service` → `segmentation-service` | **OpenFeign** | Lire les résultats et URL des masques à comparer | CB + Retry |
| `mask-review-service` → `exam-image-service` | **OpenFeign** | Dimensions de l'image et URL présignées (revue) | relais du JWT |
| Services → MinIO | SDK S3 | Lecture/écriture des objets | Identifiants par service, buckets privés |

**Pourquoi pas gRPC ?** Les échanges sont peu nombreux, orientés ressources et consommés par un navigateur : REST/JSON suffit (énoncé A2.2 : « REST suffit ») et reste lisible pour les tests et la soutenance. **Pourquoi pas WebClient ?** Les services métier sont en Spring MVC (bloquant, plus simple) : `RestClient` est le client synchrone moderne recommandé ; WebClient n'est utilisé que dans la gateway (réactive).

### Matrice des communications interservices

Lecture : ligne = émetteur, colonne = récepteur. **S** = synchrone REST, **A** = asynchrone (événement).

| ↓ émetteur / récepteur → | exam-image | segmentation | mask-review | ai-inference | MinIO | PostgreSQL |
|---|---|---|---|---|---|---|
| **Front (via gateway)** | S | S | S | — | URL présignée (GET) | — |
| **exam-image-service** | — | A `exam.imported` | — | — | S (écriture images) | S (`exam_db`) |
| **segmentation-service** | S Feign + A `segmentation.*` | — | A `segmentation.completed` | S `/predict` | S (masques) | S (`segmentation_db`) |
| **mask-review-service** | A `review.completed` | S Feign + A `review.completed` | — | — | S (masques corrigés) | S (`review_db`) |
| **ai-inference** | — | réponse S | — | — | — | — |

---

## 9. Communications asynchrones (T1.9)

**Choix : RabbitMQ** (exchange `topic` `medvision.events`).

| Clé de routage | Producteur | Consommateur(s) → file | Effet |
|---|---|---|---|
| `exam.imported` | exam-image | segmentation → `segmentation.exam-imported.q` | Segmentation automatique si `autoSegment=true` |
| `segmentation.requested` | segmentation | exam-image → `exam.segmentation-requested.q` | Statut `SEGMENTING` |
| `segmentation.completed` | segmentation | mask-review → `review.segmentation-completed.q` ; exam-image → `exam.segmentation-completed.q` | Création de la tâche de revue ; statut `SEGMENTED` puis `IN_REVIEW` |
| `segmentation.failed` | segmentation | exam-image → `exam.segmentation-failed.q` | Retour au statut `IMPORTED` + erreur affichée |
| `review.completed` | mask-review | exam-image → `exam.review-completed.q` ; segmentation → `segmentation.review-completed.q` | Statut `VALIDATED`/`REJECTED` ; statistiques d'accord par modèle |

Garanties : *publisher confirms* ; **transactional outbox** (l'événement est écrit dans la même transaction que la donnée, puis publié par un ordonnanceur) ; consommateurs **idempotents** (table `processed_event`) ; 3 tentatives avec back-off exponentiel puis **dead-letter queue** (`medvision.dlx` → `*.dlq`) ; seuls des identifiants et des clés d'objet circulent, jamais d'image (règle A1.3 du catalogue).

**Pourquoi RabbitMQ plutôt que Kafka ?** Le besoin est du *routage de commandes et d'événements métier* à faible volume (quelques événements par examen), avec accusés de réception, DLQ et retry natifs. Kafka apporte rétention longue, relecture et très haut débit — inutiles ici et plus lourds à exploiter (ZooKeeper/KRaft, partitions). L'énoncé A2.2 rappelle que les files ne sont utiles « que pour des tâches réellement mises en œuvre » : chaque événement ci-dessus a un consommateur réel.

---

## 10. Services d'infrastructure (T1.10)

| Service | Choix | Configuration clé |
|---|---|---|
| API Gateway | Spring Cloud Gateway | Routes `/api/exams/**`, `/api/data/**` → `lb://exam-image-service` ; `/api/predictions/**`, `/api/models/**` → `lb://segmentation-service` ; `/api/reviews/**` → `lb://mask-review-service`. Filtres : `TokenRelay`, `RequestRateLimiter` (option), `Retry` (GET), en-tête `X-Request-Id`. |
| Service Discovery | Eureka Server | Heartbeat 10 s ; `ai-inference` n'est pas enregistré (appelé par nom DNS Docker `ai-inference:8000`). |
| Config Server | Spring Cloud Config (backend `native`) | Un fichier par service et par profil ; secrets par variables d'environnement (`${DB_PASSWORD}`), jamais en clair dans le dépôt. |

---

## 11. Stratégie de sécurité (T1.11)

**Choix : OAuth2 / OpenID Connect avec Keycloak + JWT, Spring Security en *resource server* dans chaque service.**

1. **Authentification** : le front redirige vers Keycloak (*Authorization Code + PKCE*) ; il reçoit un *access token* JWT (5 min) et un *refresh token*.
2. **Gateway** : vérifie signature (JWKS), émetteur, expiration ; rejette en `401` avant tout routage.
3. **Défense en profondeur** : chaque service revalide le JWT et applique `@PreAuthorize` par rôle (conversion de `realm_access.roles` en `ROLE_*`).
4. **Service à service** : relais du JWT de l'utilisateur dans Feign (`RequestInterceptor`) ; pour les consommateurs d'événements, pas de jeton (réseau interne) mais l'identité de l'auteur est portée dans l'événement (`requestedBy`, `reviewer`).
5. **ai-inference** : non exposé à l'extérieur ; clé d'API interne `X-API-Key`.
6. **Données** : images dans des buckets privés ; accès uniquement par **URL présignée de 5 min** générée après contrôle des droits ; contrôle du MIME réel et de la taille ; refus de tout champ identifiant (validation Bean Validation + liste blanche).
7. **Secrets** : variables d'environnement / fichier `.env` non versionné ; Trivy et OWASP Dependency-Check en CI.

Matrice des droits :

| Opération | OPERATEUR | RADIOLOGUE | DATA_SCIENTIST | ADMIN |
|---|:-:|:-:|:-:|:-:|
| Importer un examen | ✔ | ✔ | — | ✔ |
| Importer un lot BUSI | — | — | ✔ | ✔ |
| Consulter examens / résultats | ✔ | ✔ | ✔ | ✔ |
| Lancer une segmentation | ✔ | ✔ | ✔ | ✔ |
| Prendre en charge / statuer sur une revue | — | ✔ | — | — |
| Consulter l'historique de revue | — | ✔ | ✔ | ✔ |
| Statistiques modèles | — | ✔ | ✔ | ✔ |
| Supprimer un examen | — | — | — | ✔ |

---

## 12. Résilience, monitoring et traçabilité (T1.12)

### Résilience (Resilience4j)

| Appel | Pattern | Paramètres | Repli (*fallback*) |
|---|---|---|---|
| segmentation → ai-inference | Circuit breaker + TimeLimiter | fenêtre 20 appels, ouverture à 50 % d'échec, 30 s en état ouvert, délai maximal **10 s** (le défaut de Spring Cloud, 1 s, provoquait des échecs à froid sur CPU — constaté en test) | Job `FAILED` (`AI_UNAVAILABLE`), réponse `503`, événement `segmentation.failed`, bouton « Relancer » |
| Feign (GET) | Retry + circuit breaker | 3 tentatives, back-off 200 ms × 2 | `503` structuré (RFC 7807 *Problem Details*) |
| Consommateurs RabbitMQ | Retry + DLQ | 3 tentatives, back-off exponentiel | Message en `*.dlq`, alerte Grafana |
| Démarrage | `depends_on` + *healthchecks* Docker | — | — |

### Monitoring

- **Spring Boot Actuator** (`/actuator/health`, `/actuator/prometheus`) sur chaque service ; `prometheus-fastapi-instrumentator` pour `ai-inference`.
- **Prometheus** collecte ; **Grafana** affiche trois tableaux : technique (latence p95, erreurs 5xx, état des disjoncteurs), IA (latence par modèle, nombre de prédictions, taux de rejet humain par modèle), RabbitMQ (profondeur des files, DLQ).
- Métriques métier personnalisées (Micrometer) : `medvision_predictions_total{model}`, `medvision_review_decisions_total{decision,model}`.

### Traçabilité

- **Micrometer Tracing (pont OpenTelemetry) → Zipkin** : un `traceId` couvre gateway → services → ai-inference.
- Le `traceId` est copié dans l'en-tête des messages RabbitMQ pour relier les traitements asynchrones.
- Logs JSON avec `traceId`/`spanId` (motif Logback) ; journal d'audit métier immuable dans `mask-review-service` ; chaque résultat garde `model_version` (exigence A1.5 du catalogue).

---

## 13. Diagramme d'architecture détaillé (T1.13)

Sources PlantUML : [diagrammes/architecture_globale.puml](diagrammes/architecture_globale.puml) (vue logique) et [diagrammes/deploiement.puml](diagrammes/deploiement.puml) (vue Docker). Rendu : extension VS Code « PlantUML » (Alt+D) ou <https://www.plantuml.com/plantuml>.

Vue simplifiée (Mermaid, rendue directement par GitHub et VS Code) :

```mermaid
flowchart TB
  U[Navigateur<br/>medvision-web React] -->|OIDC PKCE| KC[Keycloak]
  U -->|HTTPS + JWT| GW[api-gateway<br/>Spring Cloud Gateway :8080]
  GW --> EX[exam-image-service :8081]
  GW --> SG[segmentation-service :8082]
  GW --> RV[mask-review-service :8083]
  SG -->|Feign| EX
  RV -->|Feign| SG
  SG -->|REST /predict| AI[ai-inference FastAPI :8000<br/>U-Net + U-Net++ TorchScript]
  EX --- DB1[(exam_db)]
  SG --- DB2[(segmentation_db)]
  RV --- DB3[(review_db)]
  EX & SG & RV --- S3[(MinIO<br/>images, masques)]
  EX & SG & RV <-.->|événements| MQ{{RabbitMQ<br/>medvision.events}}
  subgraph Infra[Infrastructure transverse]
    EU[Eureka :8761]
    CF[Config Server :8888]
    OBS[Prometheus / Grafana / Zipkin]
  end
```

---

## 14. Justification des choix architecturaux (T1.14)

| Décision | Alternatives écartées | Justification |
|---|---|---|
| **3 services métier** alignés sur la fiche 3.7.7 | 1 monolithe ; 6+ services | Respect de l'énoncé (A2.2 : 2–3 services) ; chaque service = un *bounded context* avec son cycle de vie ; éviter le découpage par entité (anti-pattern « nano-services »). |
| **Inférence dans un service Python séparé** | ONNX dans la JVM (DJL) ; Spring AI | Le catalogue impose : « Spring Boot orchestre mais n'entraîne pas les réseaux dans la JVM ». Python garantit le **même prétraitement** que le notebook et permet de changer de modèle sans recompiler Java. |
| **TorchScript** pour l'export | ONNX | Export natif PyTorch, vérifié numériquement dans le notebook (`allclose`) ; ONNX reste possible (amélioration listée). |
| **REST + OpenFeign** en synchrone | gRPC, WebClient | Peu d'échanges, lisibilité, outillage (springdoc, Postman) ; Feign donne un client déclaratif intégré à Eureka et Resilience4j. |
| **RabbitMQ** en asynchrone | Kafka, appels REST en chaîne | Routage d'événements métier à faible volume, DLQ et retry natifs, exploitation légère ; découple la revue de la segmentation. |
| **Outbox + consommateurs idempotents** | Publication directe après commit | Évite la double écriture incohérente (donnée commitée mais événement perdu). |
| **PostgreSQL par service + MinIO** | Base partagée ; images en BLOB | *Database per service* ; images volumineuses en stockage objet (règle A1.3), URL présignées pour la sécurité. |
| **Keycloak OIDC + JWT** | Sessions, JWT maison | Standard, SSO, gestion des rôles sans code, PKCE pour le front ; recommandé par le catalogue (A1.2). |
| **Spring Cloud Gateway + Eureka + Config** | Nginx seul, URLs codées en dur | Exigé par T1.10 ; routage dynamique, configuration centralisée par profil. |
| **Resilience4j** | Hystrix (abandonné) | Bibliothèque maintenue, intégrée à Spring Cloud CircuitBreaker et Micrometer. |
| **Micrometer + Prometheus + Grafana + Zipkin** | ELK complet | Standard Spring Boot 3, léger pour un MVP Docker Compose. |
| **Docker Compose** | Kubernetes | Le catalogue indique que Compose suffit pour un MVP ; K8s reste une extension. |
| **U-Net++ retenu pour la production, U-Net conservé** | Un seul modèle | L'énoncé exige la comparaison et le contrôle humain ; garder les deux permet au radiologue de choisir le meilleur masque et de mesurer l'accord humain/modèle. |
