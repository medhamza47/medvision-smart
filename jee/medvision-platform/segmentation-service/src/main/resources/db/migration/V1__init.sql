-- segmentation-service — base segmentation_db — Flyway V1__init.sql
CREATE TABLE segmentation_job (
    id               UUID PRIMARY KEY,
    exam_id          UUID         NOT NULL,             -- référence logique (pas de FK inter-services)
    requested_models VARCHAR(40)  NOT NULL,             -- ex. 'UNET,UNETPP'
    status           VARCHAR(12)  NOT NULL CHECK (status IN ('PENDING','RUNNING','COMPLETED','PARTIAL','FAILED')),
    trigger          VARCHAR(10)  NOT NULL CHECK (trigger IN ('MANUAL','AUTO')),
    requested_by     VARCHAR(100) NOT NULL,
    inter_model_dice NUMERIC(6,5) CHECK (inter_model_dice BETWEEN 0 AND 1),
    error_code       VARCHAR(40),
    error_message    VARCHAR(500),
    trace_id         VARCHAR(64),
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    started_at       TIMESTAMPTZ,
    completed_at     TIMESTAMPTZ
);
CREATE INDEX idx_job_exam ON segmentation_job(exam_id, created_at DESC);
CREATE INDEX idx_job_status ON segmentation_job(status);

CREATE TABLE segmentation_result (
    id                UUID PRIMARY KEY,
    job_id            UUID          NOT NULL REFERENCES segmentation_job(id) ON DELETE CASCADE,
    model_name        VARCHAR(10)   NOT NULL CHECK (model_name IN ('UNET','UNETPP')),
    model_version     VARCHAR(60)   NOT NULL,
    threshold         NUMERIC(4,3)  NOT NULL,
    mask_object_key   VARCHAR(255)  NOT NULL,
    latency_ms        NUMERIC(10,3) NOT NULL,
    lesion_area_px    INT           NOT NULL,
    lesion_ratio      NUMERIC(7,6)  NOT NULL,
    mean_confidence   NUMERIC(6,5)  NOT NULL,
    component_count   INT           NOT NULL,
    dice_vs_reference NUMERIC(6,5),
    iou_vs_reference  NUMERIC(6,5),
    created_at        TIMESTAMPTZ   NOT NULL DEFAULT now(),
    CONSTRAINT uq_result_job_model UNIQUE (job_id, model_name)
);

CREATE TABLE model_feedback_stat (
    model_name      VARCHAR(10) NOT NULL,
    model_version   VARCHAR(60) NOT NULL,
    validated_count BIGINT      NOT NULL DEFAULT 0,
    corrected_count BIGINT      NOT NULL DEFAULT 0,
    rejected_count  BIGINT      NOT NULL DEFAULT 0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (model_name, model_version)
);

CREATE TABLE outbox_event (
    id UUID PRIMARY KEY, aggregate_type VARCHAR(50) NOT NULL, aggregate_id UUID NOT NULL,
    event_type VARCHAR(60) NOT NULL, routing_key VARCHAR(60) NOT NULL, payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(), published_at TIMESTAMPTZ
);
CREATE INDEX idx_outbox_unpublished ON outbox_event(created_at) WHERE published_at IS NULL;
CREATE TABLE processed_event (
    event_id UUID NOT NULL, consumer VARCHAR(80) NOT NULL, processed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (event_id, consumer)
);
