package com.medvision.examimage.service;

import com.medvision.common.events.Events;
import com.medvision.common.outbox.OutboxWriter;
import com.medvision.common.web.ApiException;
import com.medvision.examimage.dto.Dtos.ExamCreateRequest;
import com.medvision.examimage.dto.Dtos.ImageLocation;
import com.medvision.examimage.entity.Exam;
import com.medvision.examimage.entity.ExamImage;
import com.medvision.examimage.entity.ExamSource;
import com.medvision.examimage.entity.ExamStatus;
import com.medvision.examimage.entity.ReferenceCategory;
import com.medvision.examimage.entity.ReferenceMask;
import com.medvision.examimage.repository.ExamImageRepository;
import com.medvision.examimage.repository.ExamRepository;
import com.medvision.common.storage.MinioStorage;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.Year;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

/** Règles métier de l'examen : création, consultation, suppression, emplacement interne de l'image. */
@Service
public class ExamService {
    private final ExamRepository exams;
    private final ExamImageRepository images;
    private final ImageValidator validator;
    private final MinioStorage storage;
    private final OutboxWriter outbox;

    public ExamService(ExamRepository exams, ExamImageRepository images, ImageValidator validator,
                       MinioStorage storage, OutboxWriter outbox) {
        this.exams = exams;
        this.images = images;
        this.validator = validator;
        this.storage = storage;
        this.outbox = outbox;
    }

    /** UC2 : l'image est validée, stockée dans MinIO puis l'examen et l'événement sont écrits dans la même transaction. */
    @Transactional
    public Exam create(byte[] data, ExamCreateRequest req, String user) {
        return createInternal(data, req.pseudoPatientCode(), req.referenceCategory(), req.acquisitionDate(),
                ExamSource.UPLOAD, req.autoSegment(), user, null);
    }

    @Transactional
    public Exam createInternal(byte[] data, String pseudo, ReferenceCategory category, java.time.LocalDate date,
                               ExamSource source, boolean autoSegment, String user, ReferenceMaskData refMask) {
        ImageValidator.Checked c = validator.check(data);
        images.findBySha256(c.sha256()).ifPresent(existing -> {
            throw ApiException.conflict("duplicate-image",
                    "Image déjà importée (examen " + existing.getExam().getCode() + ", id " + existing.getExam().getId() + ")");
        });
        UUID id = UUID.randomUUID();
        String code = "EX-%d-%06d".formatted(Year.now().getValue(), exams.nextCode());
        Exam exam = new Exam(id, code, pseudo, category, date, source, autoSegment, user);
        String key = id + "." + c.extension();
        storage.put(MinioStorage.IMAGES, key, data, c.contentType());
        exam.setImage(new ExamImage(exam, key, c.contentType(), c.width(), c.height(), data.length, c.sha256()));
        if (refMask != null) {
            String mkey = id + "_mask.png";
            storage.put(MinioStorage.REFERENCE_MASKS, mkey, refMask.png(), "image/png");
            exam.setReferenceMask(new ReferenceMask(exam, mkey, refMask.lesionRatio(), refMask.components()));
        }
        exams.save(exam);
        Map<String, Object> payload = new HashMap<>();
        payload.put("examId", id.toString());
        payload.put("code", code);
        payload.put("imageObjectKey", key);
        payload.put("hasReferenceMask", refMask != null);
        payload.put("autoSegment", autoSegment);
        payload.put("importedBy", user);
        outbox.write(Events.EXAM_IMPORTED, "Exam", id, payload);
        return exam;
    }

    public record ReferenceMaskData(byte[] png, double lesionRatio, int components) {
    }

    @Transactional(readOnly = true)
    public Exam get(UUID id) {
        Exam e = exams.findById(id).orElseThrow(() -> ApiException.notFound("Examen " + id));
        e.getHistory().size();
        if (e.getImage() != null) e.getImage().getWidth();
        return e;
    }

    @Transactional(readOnly = true)
    public Page<Exam> search(ExamStatus status, ReferenceCategory category, Pageable pageable) {
        return exams.search(status, category, pageable);
    }

    @Transactional(readOnly = true)
    public MinioStorage.PresignedUrl imageUrl(UUID id) {
        Exam e = get(id);
        return storage.presign(MinioStorage.IMAGES, e.getImage().getObjectKey());
    }

    @Transactional(readOnly = true)
    public MinioStorage.PresignedUrl referenceMaskUrl(UUID id) {
        Exam e = get(id);
        if (e.getReferenceMask() == null) {
            throw ApiException.notFound("Masque de référence de l'examen " + id);
        }
        return storage.presign(MinioStorage.REFERENCE_MASKS, e.getReferenceMask().getObjectKey());
    }

    @Transactional(readOnly = true)
    public ImageLocation location(UUID id) {
        Exam e = get(id);
        var rm = e.getReferenceMask();
        return new ImageLocation(id, MinioStorage.IMAGES, e.getImage().getObjectKey(), e.getImage().getWidth(),
                e.getImage().getHeight(), rm == null ? null : MinioStorage.REFERENCE_MASKS, rm == null ? null : rm.getObjectKey(),
                e.getStatus());
    }

    @Transactional
    public void delete(UUID id) {
        Exam e = get(id);
        if (Set.of(ExamStatus.SEGMENTING, ExamStatus.IN_REVIEW).contains(e.getStatus())) {
            throw ApiException.conflict("exam-busy", "Examen en cours de segmentation ou de revue");
        }
        storage.delete(MinioStorage.IMAGES, e.getImage().getObjectKey());
        if (e.getReferenceMask() != null) {
            storage.delete(MinioStorage.REFERENCE_MASKS, e.getReferenceMask().getObjectKey());
        }
        exams.delete(e);
    }
}
