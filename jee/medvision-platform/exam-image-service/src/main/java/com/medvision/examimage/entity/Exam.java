package com.medvision.examimage.entity;

import jakarta.persistence.CascadeType;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.FetchType;
import jakarta.persistence.Id;
import jakarta.persistence.OneToMany;
import jakarta.persistence.OneToOne;
import jakarta.persistence.OrderBy;
import jakarta.persistence.PreUpdate;
import jakarta.persistence.Table;
import jakarta.persistence.Version;

import java.time.Instant;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.UUID;

/** Examen d'échographie (métadonnées FICTIVES uniquement) et sa machine à états (Sprint 1 §3). */
@Entity
@Table(name = "exam")
public class Exam {
    @Id
    private UUID id;
    @Column(nullable = false, unique = true)
    private String code;
    @Column(name = "pseudo_patient_code", nullable = false)
    private String pseudoPatientCode;
    @Enumerated(EnumType.STRING)
    @Column(name = "reference_category")
    private ReferenceCategory referenceCategory;
    @Column(nullable = false)
    private String modality = "ULTRASOUND";
    @Column(name = "acquisition_date")
    private LocalDate acquisitionDate;
    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private ExamStatus status = ExamStatus.IMPORTED;
    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private ExamSource source;
    @Column(name = "auto_segment", nullable = false)
    private boolean autoSegment;
    @Column(name = "created_by", nullable = false)
    private String createdBy;
    @Column(name = "created_at", nullable = false)
    private Instant createdAt = Instant.now();
    @Column(name = "updated_at", nullable = false)
    private Instant updatedAt = Instant.now();
    @Version
    private Long version;          // null à la création => persist (et non merge) avec un id assigné
    @OneToOne(mappedBy = "exam", cascade = CascadeType.ALL, orphanRemoval = true, fetch = FetchType.LAZY)
    private ExamImage image;
    @OneToOne(mappedBy = "exam", cascade = CascadeType.ALL, orphanRemoval = true, fetch = FetchType.LAZY)
    private ReferenceMask referenceMask;
    @OneToMany(mappedBy = "exam", cascade = CascadeType.ALL, orphanRemoval = true)
    @OrderBy("changedAt ASC")
    private List<ExamStatusHistory> history = new ArrayList<>();

    private static final java.util.Map<ExamStatus, Set<ExamStatus>> ALLOWED = java.util.Map.of(
            ExamStatus.IMPORTED, Set.of(ExamStatus.SEGMENTING),
            ExamStatus.SEGMENTING, Set.of(ExamStatus.SEGMENTED, ExamStatus.IN_REVIEW, ExamStatus.IMPORTED,
                    ExamStatus.VALIDATED, ExamStatus.REJECTED),   // restauration après un échec de re-segmentation
            ExamStatus.SEGMENTED, Set.of(ExamStatus.IN_REVIEW, ExamStatus.SEGMENTING),
            ExamStatus.IN_REVIEW, Set.of(ExamStatus.VALIDATED, ExamStatus.REJECTED, ExamStatus.SEGMENTING),
            ExamStatus.VALIDATED, Set.of(ExamStatus.SEGMENTING),
            ExamStatus.REJECTED, Set.of(ExamStatus.SEGMENTING));

    protected Exam() {
    }

    public Exam(UUID id, String code, String pseudoPatientCode, ReferenceCategory category, LocalDate acquisitionDate,
                ExamSource source, boolean autoSegment, String createdBy) {
        this.id = id;
        this.code = code;
        this.pseudoPatientCode = pseudoPatientCode;
        this.referenceCategory = category;
        this.acquisitionDate = acquisitionDate;
        this.source = source;
        this.autoSegment = autoSegment;
        this.createdBy = createdBy;
        this.history.add(new ExamStatusHistory(this, null, ExamStatus.IMPORTED, "création", null));
    }

    /** Transition contrôlée ; renvoie false si la transition n'est pas autorisée (événement ignoré). */
    public boolean changeStatus(ExamStatus to, String reason, UUID eventId) {
        if (status == to || !ALLOWED.getOrDefault(status, Set.of()).contains(to)) {
            return false;
        }
        history.add(new ExamStatusHistory(this, status, to, reason, eventId));
        status = to;
        return true;
    }

    public boolean canBeSegmented() {
        return status != ExamStatus.SEGMENTING;
    }

    /** Statut avant la dernière transition vers SEGMENTING (pour restaurer après un échec). */
    public ExamStatus statusBeforeSegmenting() {
        for (int i = history.size() - 1; i >= 0; i--) {
            if (history.get(i).getToStatus() == ExamStatus.SEGMENTING && history.get(i).getFromStatus() != null) {
                return history.get(i).getFromStatus();
            }
        }
        return ExamStatus.IMPORTED;
    }

    @PreUpdate
    void touch() {
        updatedAt = Instant.now();
    }

    public UUID getId() { return id; }
    public String getCode() { return code; }
    public String getPseudoPatientCode() { return pseudoPatientCode; }
    public ReferenceCategory getReferenceCategory() { return referenceCategory; }
    public String getModality() { return modality; }
    public LocalDate getAcquisitionDate() { return acquisitionDate; }
    public ExamStatus getStatus() { return status; }
    public ExamSource getSource() { return source; }
    public boolean isAutoSegment() { return autoSegment; }
    public String getCreatedBy() { return createdBy; }
    public Instant getCreatedAt() { return createdAt; }
    public Instant getUpdatedAt() { return updatedAt; }
    public ExamImage getImage() { return image; }
    public void setImage(ExamImage image) { this.image = image; }
    public ReferenceMask getReferenceMask() { return referenceMask; }
    public void setReferenceMask(ReferenceMask referenceMask) { this.referenceMask = referenceMask; }
    public List<ExamStatusHistory> getHistory() { return history; }
}
