-- Exécuté au premier démarrage de PostgreSQL : une base logique et un utilisateur par service.
CREATE USER exam_user WITH PASSWORD 'exam_pwd';
CREATE USER segmentation_user WITH PASSWORD 'segmentation_pwd';
CREATE USER review_user WITH PASSWORD 'review_pwd';
CREATE USER keycloak WITH PASSWORD 'keycloak_pwd';
CREATE DATABASE exam_db OWNER exam_user;
CREATE DATABASE segmentation_db OWNER segmentation_user;
CREATE DATABASE review_db OWNER review_user;
CREATE DATABASE keycloak_db OWNER keycloak;
REVOKE CONNECT ON DATABASE exam_db, segmentation_db, review_db FROM PUBLIC;
