package com.medvision.segmentation.entity;

import com.medvision.segmentation.entity.Enums.JobStatus;
import com.medvision.segmentation.entity.Enums.JobTrigger;
import com.medvision.segmentation.entity.Enums.ModelName;
import jakarta.persistence.CascadeType;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.Id;
import jakarta.persistence.OneToMany;
import jakarta.persistence.Table;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.UUID;
import java.util.stream.Collectors;

@Entity
@Table(name = "segmentation_job")
public class SegmentationJob {
    @Id
    private UUID id;
    @Column(name = "exam_id", nullable = false)
    private UUID examId;
    @Column(name = "requested_models", nullable = false)
    private String requestedModels;
    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private JobStatus status;
    @Enumerated(EnumType.STRING)
    @Column(name = "\"trigger\"", nullable = false)
    private JobTrigger trigger;
    @Column(name = "requested_by", nullable = false)
    private String requestedBy;
    @Column(name = "inter_model_dice", precision = 6, scale = 5)
    private BigDecimal interModelDice;
    @Column(name = "error_code")
    private String errorCode;
    @Column(name = "error_message")
    private String errorMessage;
    @Column(name = "trace_id")
    private String traceId;
    @Column(name = "created_at", nullable = false)
    private Instant createdAt = Instant.now();
    @Column(name = "started_at")
    private Instant startedAt;
    @Column(name = "completed_at")
    private Instant completedAt;
    @OneToMany(mappedBy = "job", cascade = CascadeType.ALL, orphanRemoval = true)
    private List<SegmentationResult> results = new ArrayList<>();

    protected SegmentationJob() {
    }

    public SegmentationJob(UUID examId, List<ModelName> models, JobTrigger trigger, String requestedBy, String traceId) {
        this.id = UUID.randomUUID();
        this.examId = examId;
        this.requestedModels = models.stream().map(Enum::name).collect(Collectors.joining(","));
        this.status = JobStatus.RUNNING;
        this.trigger = trigger;
        this.requestedBy = requestedBy;
        this.traceId = traceId;
        this.startedAt = Instant.now();
    }

    public void finish(Double interDice, String errorCode, String errorMessage) {
        long ok = results.size();
        int requested = models().size();
        this.status = ok == 0 ? JobStatus.FAILED : (ok < requested ? JobStatus.PARTIAL : JobStatus.COMPLETED);
        this.interModelDice = interDice == null ? null : BigDecimal.valueOf(interDice).setScale(5, RoundingMode.HALF_UP);
        this.errorCode = errorCode;
        this.errorMessage = errorMessage == null ? null : errorMessage.substring(0, Math.min(500, errorMessage.length()));
        this.completedAt = Instant.now();
    }

    public List<ModelName> models() {
        return Arrays.stream(requestedModels.split(",")).map(ModelName::valueOf).toList();
    }

    public UUID getId() { return id; }
    public UUID getExamId() { return examId; }
    public JobStatus getStatus() { return status; }
    public JobTrigger getTrigger() { return trigger; }
    public String getRequestedBy() { return requestedBy; }
    public Double getInterModelDice() { return interModelDice == null ? null : interModelDice.doubleValue(); }
    public String getErrorCode() { return errorCode; }
    public String getErrorMessage() { return errorMessage; }
    public String getTraceId() { return traceId; }
    public Instant getCreatedAt() { return createdAt; }
    public Instant getCompletedAt() { return completedAt; }
    public List<SegmentationResult> getResults() { return results; }
}
