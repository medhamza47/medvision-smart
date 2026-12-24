package com.medvision.examimage.dto;

import com.medvision.examimage.entity.ExamSource;
import com.medvision.examimage.entity.ExamStatus;
import com.medvision.examimage.entity.ReferenceCategory;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.PastOrPresent;
import jakarta.validation.constraints.Pattern;

import java.time.Instant;
import java.time.LocalDate;
import java.util.List;
import java.util.UUID;

/** DTO de l'API (Sprint 2 §7.1). Aucun champ identifiant n'existe : un champ inconnu provoque une erreur 400. */
public final class Dtos {
    private Dtos() {
    }

    public record ExamCreateRequest(
            @NotBlank @Pattern(regexp = "^P-\\d{4,6}$", message = "format attendu : P-0000 (code pseudonyme)") String pseudoPatientCode,
            @PastOrPresent LocalDate acquisitionDate,
            ReferenceCategory referenceCategory,
            boolean autoSegment) {
    }

    public record ImageInfo(int width, int height, String contentType, long sizeBytes) {
    }

    public record ExamResponse(UUID id, String code, String pseudoPatientCode, ReferenceCategory referenceCategory,
                               LocalDate acquisitionDate, ExamStatus status, ExamSource source, ImageInfo image,
                               boolean hasReferenceMask, String createdBy, Instant createdAt, Instant updatedAt) {
    }

    public record ExamSummary(UUID id, String code, String pseudoPatientCode, ReferenceCategory referenceCategory,
                              ExamStatus status, ExamSource source, Instant createdAt) {
    }

    public record PresignedUrlResponse(String url, Instant expiresAt) {
    }

    public record StatusChange(ExamStatus fromStatus, ExamStatus toStatus, String reason, UUID eventId, Instant changedAt) {
    }

    public record ImageLocation(UUID examId, String bucket, String objectKey, int width, int height,
                                String referenceMaskBucket, String referenceMaskKey, ExamStatus status) {
    }

    public record ImportError(String file, String reason) {
    }

    public record ImportReport(int imported, int skipped, List<UUID> examIds, List<ImportError> errors) {
    }
}
