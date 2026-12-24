package com.medvision.review.entity;

import com.medvision.common.web.ApiException;
import com.medvision.review.entity.Enums.Priority;
import com.medvision.review.entity.Enums.TaskStatus;
import jakarta.persistence.CascadeType;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.Id;
import jakarta.persistence.OneToMany;
import jakarta.persistence.OneToOne;
import jakarta.persistence.OrderBy;
import jakarta.persistence.Table;
import jakarta.persistence.Version;
import org.springframework.http.HttpStatus;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/** Tâche de revue d'un job de segmentation ; verrou optimiste (@Version) contre les décisions concurrentes. */
@Entity
@Table(name = "review_task")
public class ReviewTask {
    @Id
    private UUID id;
    @Column(name = "exam_id", nullable = false)
    private UUID examId;
    @Column(name = "job_id", nullable = false, unique = true)
    private UUID jobId;
    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private TaskStatus status = TaskStatus.TODO;
    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private Priority priority;
    @Column(name = "inter_model_dice", precision = 6, scale = 5)
    private BigDecimal interModelDice;
    @Column(name = "assigned_to")
    private String assignedTo;
    @Column(name = "created_at", nullable = false)
    private Instant createdAt = Instant.now();
    @Column(name = "claimed_at")
    private Instant claimedAt;
    @Column(name = "closed_at")
    private Instant closedAt;
    @Version
    private Long version;          // null tant que la tâche n'est pas persistée => persist (et non merge) avec un id assigné
    @OneToOne(mappedBy = "task", cascade = CascadeType.ALL)
    private ReviewDecision decision;
    @OneToMany(mappedBy = "task", cascade = {CascadeType.PERSIST, CascadeType.MERGE})
    @OrderBy("at ASC")
    private List<ReviewAuditEntry> audit = new ArrayList<>();

    protected ReviewTask() {
    }

    public ReviewTask(UUID examId, UUID jobId, Double interModelDice, double highBelow) {
        this.id = UUID.randomUUID();
        this.examId = examId;
        this.jobId = jobId;
        this.interModelDice = interModelDice == null ? null : BigDecimal.valueOf(interModelDice).setScale(5, RoundingMode.HALF_UP);
        this.priority = interModelDice != null && interModelDice < highBelow ? Priority.HIGH : Priority.NORMAL;
        audit.add(new ReviewAuditEntry(this, Enums.AuditAction.CREATED, "system",
                Map.of("interModelDice", String.valueOf(interModelDice), "priority", priority.name())));
    }

    public void claim(String user) {
        if (status != TaskStatus.TODO) {
            throw ApiException.conflict("task-not-available", "Tâche déjà prise en charge par " + assignedTo);
        }
        status = TaskStatus.IN_PROGRESS;
        assignedTo = user;
        claimedAt = Instant.now();
        audit.add(new ReviewAuditEntry(this, Enums.AuditAction.CLAIMED, user, Map.of()));
    }

    public void release(String user) {
        requireOwner(user);
        status = TaskStatus.TODO;
        assignedTo = null;
        claimedAt = null;
        audit.add(new ReviewAuditEntry(this, Enums.AuditAction.RELEASED, user, Map.of()));
    }

    public void decide(ReviewDecision d, String user) {
        requireOwner(user);
        this.decision = d;
        this.status = TaskStatus.DONE;
        this.closedAt = Instant.now();
        audit.add(new ReviewAuditEntry(this, Enums.AuditAction.DECIDED, user,
                Map.of("decision", d.getDecision().name(), "chosenModel", String.valueOf(d.getChosenModel()))));
    }

    private void requireOwner(String user) {
        if (status != TaskStatus.IN_PROGRESS) {
            throw ApiException.conflict("task-not-in-progress", "La tâche doit d'abord être prise en charge");
        }
        if (!user.equals(assignedTo)) {
            throw new ApiException(HttpStatus.FORBIDDEN, "not-assignee", "Tâche prise en charge par " + assignedTo);
        }
    }

    public UUID getId() { return id; }
    public UUID getExamId() { return examId; }
    public UUID getJobId() { return jobId; }
    public TaskStatus getStatus() { return status; }
    public Priority getPriority() { return priority; }
    public Double getInterModelDice() { return interModelDice == null ? null : interModelDice.doubleValue(); }
    public String getAssignedTo() { return assignedTo; }
    public Instant getCreatedAt() { return createdAt; }
    public Instant getClaimedAt() { return claimedAt; }
    public Instant getClosedAt() { return closedAt; }
    public long getVersion() { return version == null ? 0 : version; }
    public ReviewDecision getDecision() { return decision; }
    public List<ReviewAuditEntry> getAudit() { return audit; }
}
