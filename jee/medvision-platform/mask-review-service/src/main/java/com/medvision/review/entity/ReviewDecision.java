package com.medvision.review.entity;

import com.medvision.review.entity.Enums.DecisionType;
import com.medvision.review.entity.Enums.ModelName;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.OneToOne;
import jakarta.persistence.Table;

import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "review_decision")
public class ReviewDecision {
    @Id
    private UUID id;
    @OneToOne
    @JoinColumn(name = "task_id", nullable = false, unique = true)
    private ReviewTask task;
    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private DecisionType decision;
    @Enumerated(EnumType.STRING)
    @Column(name = "chosen_model")
    private ModelName chosenModel;
    @Column(name = "chosen_result_id")
    private UUID chosenResultId;
    @Column(name = "corrected_mask_object_key")
    private String correctedMaskObjectKey;
    private String comment;
    @Column(nullable = false)
    private String reviewer;
    @Column(name = "decided_at", nullable = false)
    private Instant decidedAt = Instant.now();

    protected ReviewDecision() {
    }

    public ReviewDecision(ReviewTask task, DecisionType decision, ModelName chosenModel, UUID chosenResultId,
                          String correctedMaskObjectKey, String comment, String reviewer) {
        this.id = UUID.randomUUID();
        this.task = task;
        this.decision = decision;
        this.chosenModel = chosenModel;
        this.chosenResultId = chosenResultId;
        this.correctedMaskObjectKey = correctedMaskObjectKey;
        this.comment = comment;
        this.reviewer = reviewer;
    }

    public DecisionType getDecision() { return decision; }
    public ModelName getChosenModel() { return chosenModel; }
    public UUID getChosenResultId() { return chosenResultId; }
    public String getCorrectedMaskObjectKey() { return correctedMaskObjectKey; }
    public String getComment() { return comment; }
    public String getReviewer() { return reviewer; }
    public Instant getDecidedAt() { return decidedAt; }
}
