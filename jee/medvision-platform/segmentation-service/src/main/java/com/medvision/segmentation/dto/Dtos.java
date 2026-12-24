package com.medvision.segmentation.dto;

import com.medvision.segmentation.entity.Enums.JobStatus;
import com.medvision.segmentation.entity.Enums.ModelName;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;

import java.time.Instant;
import java.util.List;
import java.util.UUID;

/** DTO de l'API segmentation (Sprint 2, §7.2). */
public final class Dtos {
    private Dtos() {
    }

    public record PredictionRequest(@NotNull UUID examId, @NotEmpty List<ModelName> models) {
    }

    public record ResultDto(UUID resultId, ModelName model, String modelVersion, double threshold, double latencyMs,
                            double lesionRatio, double meanConfidence, int componentCount,
                            Double diceVsReference, Double iouVsReference) {
    }

    public record PredictionResponse(UUID id, UUID examId, JobStatus status, Double interModelDice, List<ResultDto> results,
                                     String requestedBy, String errorCode, String errorMessage, Instant createdAt,
                                     Instant completedAt) {
    }

    public record PresignedUrlResponse(String url, Instant expiresAt) {
    }

    public record FeedbackDto(String model, String version, long validated, long corrected, long rejected, double acceptanceRate) {
    }
}
