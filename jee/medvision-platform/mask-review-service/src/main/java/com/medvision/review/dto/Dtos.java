package com.medvision.review.dto;

import com.medvision.review.client.Clients;
import com.medvision.review.entity.Enums.DecisionType;
import com.medvision.review.entity.Enums.ModelName;
import com.medvision.review.entity.Enums.Priority;
import com.medvision.review.entity.Enums.TaskStatus;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/** DTO de l'API de revue (Sprint 2, §7.3). */
public final class Dtos {
    private Dtos() {
    }

    public record ReviewTaskSummary(UUID id, UUID examId, UUID jobId, TaskStatus status, Priority priority,
                                    Double interModelDice, String assignedTo, Instant createdAt, long version) {
    }

    public record MaskView(String model, Clients.Result result, String maskUrl) {
    }

    public record ReviewTaskDetail(ReviewTaskSummary task, String imageUrl, String referenceMaskUrl, int width, int height,
                                   List<MaskView> masks, ReviewDecisionResponse decision) {
    }

    public record DecisionRequest(@NotNull DecisionType decision, ModelName chosenModel,
                                  @Size(max = 1000) String comment, @NotNull Long version) {
    }

    public record ReviewDecisionResponse(UUID taskId, DecisionType decision, ModelName chosenModel, UUID chosenResultId,
                                         boolean correctedMask, String comment, String reviewer, Instant decidedAt) {
    }

    public record AuditEntryDto(String action, String actor, Map<String, String> details, Instant at) {
    }

    public record ReviewStats(long total, long todo, long inProgress, long validated, long corrected, long rejected,
                              Map<String, Long> chosenByModel, Double meanMinutesClaimToDecision) {
    }
}
