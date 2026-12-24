package com.medvision.review.entity;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.Table;
import org.hibernate.annotations.Immutable;
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.type.SqlTypes;

import java.time.Instant;
import java.util.Map;

/** Journal d'audit immuable (insertions seulement ; la base refuse UPDATE et DELETE). */
@Entity
@Immutable
@Table(name = "review_audit_entry")
public class ReviewAuditEntry {
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;
    @ManyToOne
    @JoinColumn(name = "task_id", nullable = false)
    private ReviewTask task;
    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private Enums.AuditAction action;
    @Column(nullable = false)
    private String actor;
    @JdbcTypeCode(SqlTypes.JSON)
    @Column(columnDefinition = "jsonb")
    private Map<String, String> details;
    @Column(nullable = false)
    private Instant at = Instant.now();

    protected ReviewAuditEntry() {
    }

    ReviewAuditEntry(ReviewTask task, Enums.AuditAction action, String actor, Map<String, String> details) {
        this.task = task;
        this.action = action;
        this.actor = actor;
        this.details = details;
    }

    public Enums.AuditAction getAction() { return action; }
    public String getActor() { return actor; }
    public Map<String, String> getDetails() { return details; }
    public Instant getAt() { return at; }
}
