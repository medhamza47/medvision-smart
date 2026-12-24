package com.medvision.examimage.entity;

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

import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "exam_status_history")
public class ExamStatusHistory {
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;
    @ManyToOne
    @JoinColumn(name = "exam_id", nullable = false)
    private Exam exam;
    @Enumerated(EnumType.STRING)
    @Column(name = "from_status")
    private ExamStatus fromStatus;
    @Enumerated(EnumType.STRING)
    @Column(name = "to_status", nullable = false)
    private ExamStatus toStatus;
    private String reason;
    @Column(name = "event_id")
    private UUID eventId;
    @Column(name = "changed_at", nullable = false)
    private Instant changedAt = Instant.now();

    protected ExamStatusHistory() {
    }

    ExamStatusHistory(Exam exam, ExamStatus from, ExamStatus to, String reason, UUID eventId) {
        this.exam = exam;
        this.fromStatus = from;
        this.toStatus = to;
        this.reason = reason;
        this.eventId = eventId;
    }

    public ExamStatus getFromStatus() { return fromStatus; }
    public ExamStatus getToStatus() { return toStatus; }
    public String getReason() { return reason; }
    public UUID getEventId() { return eventId; }
    public Instant getChangedAt() { return changedAt; }
}
