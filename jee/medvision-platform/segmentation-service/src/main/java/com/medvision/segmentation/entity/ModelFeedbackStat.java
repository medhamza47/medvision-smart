package com.medvision.segmentation.entity;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.IdClass;
import jakarta.persistence.Table;

import java.io.Serializable;
import java.time.Instant;
import java.util.Objects;

/** Accord humain/modèle : décisions des radiologues par modèle et par version. */
@Entity
@Table(name = "model_feedback_stat")
@IdClass(ModelFeedbackStat.Key.class)
public class ModelFeedbackStat {
    @Id
    @Column(name = "model_name")
    private String modelName;
    @Id
    @Column(name = "model_version")
    private String modelVersion;
    @Column(name = "validated_count")
    private long validatedCount;
    @Column(name = "corrected_count")
    private long correctedCount;
    @Column(name = "rejected_count")
    private long rejectedCount;
    @Column(name = "updated_at")
    private Instant updatedAt = Instant.now();

    protected ModelFeedbackStat() {
    }

    public ModelFeedbackStat(String modelName, String modelVersion) {
        this.modelName = modelName;
        this.modelVersion = modelVersion;
    }

    public void record(String decision) {
        switch (decision) {
            case "VALIDATED" -> validatedCount++;
            case "CORRECTED" -> correctedCount++;
            default -> rejectedCount++;
        }
        updatedAt = Instant.now();
    }

    public double acceptanceRate() {
        long total = validatedCount + correctedCount + rejectedCount;
        return total == 0 ? 0 : (double) validatedCount / total;
    }

    public String getModelName() { return modelName; }
    public String getModelVersion() { return modelVersion; }
    public long getValidatedCount() { return validatedCount; }
    public long getCorrectedCount() { return correctedCount; }
    public long getRejectedCount() { return rejectedCount; }

    public static class Key implements Serializable {
        private String modelName;
        private String modelVersion;

        public Key() {
        }

        public Key(String m, String v) {
            this.modelName = m;
            this.modelVersion = v;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof Key k && Objects.equals(modelName, k.modelName) && Objects.equals(modelVersion, k.modelVersion);
        }

        @Override
        public int hashCode() {
            return Objects.hash(modelName, modelVersion);
        }
    }
}
