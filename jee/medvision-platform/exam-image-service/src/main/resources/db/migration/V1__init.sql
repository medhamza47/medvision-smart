-- exam-image-service — base exam_db — Flyway V1__init.sql
CREATE TABLE exam (
    id                  UUID PRIMARY KEY,
    code                VARCHAR(20)  NOT NULL UNIQUE,              -- EX-AAAA-NNNNNN
    pseudo_patient_code VARCHAR(12)  NOT NULL CHECK (pseudo_patient_code ~ '^P-[0-9]{4,6}$'),
    reference_category  VARCHAR(10)  CHECK (reference_category IN ('BENIGN','MALIGNANT','NORMAL')),
    modality            VARCHAR(20)  NOT NULL DEFAULT 'ULTRASOUND',
    acquisition_date    DATE,
    status              VARCHAR(20)  NOT NULL CHECK (status IN ('IMPORTED','SEGMENTING','SEGMENTED','IN_REVIEW','VALIDATED','REJECTED')),
    source              VARCHAR(20)  NOT NULL CHECK (source IN ('UPLOAD','BUSI_IMPORT')),
    auto_segment        BOOLEAN      NOT NULL DEFAULT FALSE,
    created_by          VARCHAR(100) NOT NULL,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    version             BIGINT       NOT NULL DEFAULT 0
);
CREATE INDEX idx_exam_status ON exam(status);
CREATE INDEX idx_exam_created_at ON exam(created_at DESC);

CREATE TABLE exam_image (
    id           UUID PRIMARY KEY,
    exam_id      UUID         NOT NULL UNIQUE REFERENCES exam(id) ON DELETE CASCADE,   -- 1-1
    object_key   VARCHAR(255) NOT NULL,
    content_type VARCHAR(50)  NOT NULL CHECK (content_type IN ('image/png','image/jpeg')),
    width        INT          NOT NULL CHECK (width >= 64),
    height       INT          NOT NULL CHECK (height >= 64),
    size_bytes   BIGINT       NOT NULL CHECK (size_bytes <= 10485760),
    sha256       CHAR(64)     NOT NULL UNIQUE,
    uploaded_at  TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE TABLE reference_mask (
    id              UUID PRIMARY KEY,
    exam_id         UUID          NOT NULL UNIQUE REFERENCES exam(id) ON DELETE CASCADE, -- 0..1
    object_key      VARCHAR(255)  NOT NULL,
    lesion_ratio    NUMERIC(7,6)  NOT NULL CHECK (lesion_ratio BETWEEN 0 AND 1),
    component_count INT           NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ   NOT NULL DEFAULT now()
);

CREATE TABLE exam_status_history (
    id          BIGSERIAL PRIMARY KEY,
    exam_id     UUID        NOT NULL REFERENCES exam(id) ON DELETE CASCADE,
    from_status VARCHAR(20),
    to_status   VARCHAR(20) NOT NULL,
    reason      VARCHAR(255),
    event_id    UUID,
    changed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_history_exam ON exam_status_history(exam_id, changed_at);

-- Tables techniques : transactional outbox + idempotence des consommateurs
CREATE TABLE outbox_event (
    id             UUID PRIMARY KEY,
    aggregate_type VARCHAR(50)  NOT NULL,
    aggregate_id   UUID         NOT NULL,
    event_type     VARCHAR(60)  NOT NULL,
    routing_key    VARCHAR(60)  NOT NULL,
    payload        JSONB        NOT NULL,
    created_at     TIMESTAMPTZ  NOT NULL DEFAULT now(),
    published_at   TIMESTAMPTZ
);
CREATE INDEX idx_outbox_unpublished ON outbox_event(created_at) WHERE published_at IS NULL;

CREATE TABLE processed_event (
    event_id     UUID        NOT NULL,
    consumer     VARCHAR(80) NOT NULL,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (event_id, consumer)
);
