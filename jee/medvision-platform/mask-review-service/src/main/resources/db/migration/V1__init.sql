-- mask-review-service — base review_db — Flyway V1__init.sql
CREATE TABLE review_task (
    id               UUID PRIMARY KEY,
    exam_id          UUID         NOT NULL,               -- référence logique
    job_id           UUID         NOT NULL UNIQUE,        -- une revue par job (idempotence)
    status           VARCHAR(12)  NOT NULL CHECK (status IN ('TODO','IN_PROGRESS','DONE')),
    priority         VARCHAR(6)   NOT NULL CHECK (priority IN ('NORMAL','HIGH')),
    inter_model_dice NUMERIC(6,5),
    assigned_to      VARCHAR(100),
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    claimed_at       TIMESTAMPTZ,
    closed_at        TIMESTAMPTZ,
    version          BIGINT       NOT NULL DEFAULT 0,      -- verrou optimiste (@Version)
    CONSTRAINT ck_assigned CHECK (status = 'TODO' OR assigned_to IS NOT NULL)
);
CREATE INDEX idx_task_queue ON review_task(status, priority DESC, created_at);

CREATE TABLE review_decision (
    id                        UUID PRIMARY KEY,
    task_id                   UUID          NOT NULL UNIQUE REFERENCES review_task(id),   -- 0..1
    decision                  VARCHAR(10)   NOT NULL CHECK (decision IN ('VALIDATED','CORRECTED','REJECTED')),
    chosen_model              VARCHAR(10)   CHECK (chosen_model IN ('UNET','UNETPP')),
    chosen_result_id          UUID,
    corrected_mask_object_key VARCHAR(255),
    comment                   VARCHAR(1000),
    reviewer                  VARCHAR(100)  NOT NULL,
    decided_at                TIMESTAMPTZ   NOT NULL DEFAULT now(),
    CONSTRAINT ck_rejected_comment CHECK (decision <> 'REJECTED' OR comment IS NOT NULL),
    CONSTRAINT ck_corrected_mask  CHECK (decision <> 'CORRECTED' OR corrected_mask_object_key IS NOT NULL)
);

CREATE TABLE review_audit_entry (
    id      BIGSERIAL PRIMARY KEY,
    task_id UUID         NOT NULL REFERENCES review_task(id),
    action  VARCHAR(10)  NOT NULL CHECK (action IN ('CREATED','CLAIMED','RELEASED','DECIDED')),
    actor   VARCHAR(100) NOT NULL,
    details JSONB,
    at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);
CREATE INDEX idx_audit_task ON review_audit_entry(task_id, at);
-- Journal immuable : interdire UPDATE/DELETE
CREATE RULE no_update_audit AS ON UPDATE TO review_audit_entry DO INSTEAD NOTHING;
CREATE RULE no_delete_audit AS ON DELETE TO review_audit_entry DO INSTEAD NOTHING;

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
