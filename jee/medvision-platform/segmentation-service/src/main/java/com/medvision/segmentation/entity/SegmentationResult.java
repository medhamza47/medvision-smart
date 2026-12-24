package com.medvision.segmentation.entity;

import com.medvision.segmentation.entity.Enums.ModelName;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.Table;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.Instant;
import java.util.UUID;

/** Résultat d'un modèle : masque (clé MinIO), version, seuil, latence et métriques (exigence A1.5 du catalogue). */
@Entity
@Table(name = "segmentation_result")
public class SegmentationResult {
    @Id
    private UUID id;
    @ManyToOne
    @JoinColumn(name = "job_id", nullable = false)
    private SegmentationJob job;
    @Enumerated(EnumType.STRING)
    @Column(name = "model_name", nullable = false)
    private ModelName modelName;
    @Column(name = "model_version", nullable = false)
    private String modelVersion;
    @Column(nullable = false, precision = 4, scale = 3)
    private BigDecimal threshold;
    @Column(name = "mask_object_key", nullable = false)
    private String maskObjectKey;
    @Column(name = "latency_ms", nullable = false, precision = 10, scale = 3)
    private BigDecimal latencyMs;
    @Column(name = "lesion_area_px", nullable = false)
    private int lesionAreaPx;
    @Column(name = "lesion_ratio", nullable = false, precision = 7, scale = 6)
    private BigDecimal lesionRatio;
    @Column(name = "mean_confidence", nullable = false, precision = 6, scale = 5)
    private BigDecimal meanConfidence;
    @Column(name = "component_count", nullable = false)
    private int componentCount;
    @Column(name = "dice_vs_reference", precision = 6, scale = 5)
    private BigDecimal diceVsReference;
    @Column(name = "iou_vs_reference", precision = 6, scale = 5)
    private BigDecimal iouVsReference;
    @Column(name = "created_at", nullable = false)
    private Instant createdAt = Instant.now();

    protected SegmentationResult() {
    }

    public SegmentationResult(SegmentationJob job, ModelName model, String version, double threshold, String maskKey,
                              double latencyMs, int area, double ratio, double meanConfidence, int components,
                              Double diceRef, Double iouRef) {
        this.id = UUID.randomUUID();
        this.job = job;
        this.modelName = model;
        this.modelVersion = version;
        this.threshold = bd(threshold, 3);
        this.maskObjectKey = maskKey;
        this.latencyMs = bd(latencyMs, 3);
        this.lesionAreaPx = area;
        this.lesionRatio = bd(ratio, 6);
        this.meanConfidence = bd(Math.max(0, Math.min(1, meanConfidence)), 5);
        this.componentCount = components;
        this.diceVsReference = diceRef == null ? null : bd(diceRef, 5);
        this.iouVsReference = iouRef == null ? null : bd(iouRef, 5);
    }

    private static BigDecimal bd(double v, int scale) {
        return BigDecimal.valueOf(v).setScale(scale, RoundingMode.HALF_UP);
    }

    private static Double d(BigDecimal v) {
        return v == null ? null : v.doubleValue();
    }

    public UUID getId() { return id; }
    public SegmentationJob getJob() { return job; }
    public ModelName getModelName() { return modelName; }
    public String getModelVersion() { return modelVersion; }
    public double getThreshold() { return threshold.doubleValue(); }
    public String getMaskObjectKey() { return maskObjectKey; }
    public double getLatencyMs() { return latencyMs.doubleValue(); }
    public int getLesionAreaPx() { return lesionAreaPx; }
    public double getLesionRatio() { return lesionRatio.doubleValue(); }
    public double getMeanConfidence() { return meanConfidence.doubleValue(); }
    public int getComponentCount() { return componentCount; }
    public Double getDiceVsReference() { return d(diceVsReference); }
    public Double getIouVsReference() { return d(iouVsReference); }
}
