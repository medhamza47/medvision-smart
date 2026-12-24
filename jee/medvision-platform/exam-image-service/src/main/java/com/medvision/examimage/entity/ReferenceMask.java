package com.medvision.examimage.entity;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.OneToOne;
import jakarta.persistence.Table;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.Instant;
import java.util.UUID;

/** Masque de référence (import BUSI) : sert à calculer Dice/IoU en ligne, jamais à l'entraînement. */
@Entity
@Table(name = "reference_mask")
public class ReferenceMask {
    @Id
    private UUID id;
    @OneToOne
    @JoinColumn(name = "exam_id", nullable = false, unique = true)
    private Exam exam;
    @Column(name = "object_key", nullable = false)
    private String objectKey;
    @Column(name = "lesion_ratio", nullable = false, precision = 7, scale = 6)
    private BigDecimal lesionRatio;
    @Column(name = "component_count", nullable = false)
    private int componentCount;
    @Column(name = "created_at", nullable = false)
    private Instant createdAt = Instant.now();

    protected ReferenceMask() {
    }

    public ReferenceMask(Exam exam, String objectKey, double lesionRatio, int componentCount) {
        this.id = UUID.randomUUID();
        this.exam = exam;
        this.objectKey = objectKey;
        this.lesionRatio = BigDecimal.valueOf(lesionRatio).setScale(6, RoundingMode.HALF_UP);
        this.componentCount = componentCount;
    }

    public String getObjectKey() { return objectKey; }
    public double getLesionRatio() { return lesionRatio.doubleValue(); }
}
