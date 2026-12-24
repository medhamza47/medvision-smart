package com.medvision.review.service;

import com.medvision.common.events.Events;
import com.medvision.common.outbox.OutboxWriter;
import com.medvision.common.storage.MinioStorage;
import com.medvision.common.web.ApiException;
import com.medvision.review.client.Clients;
import com.medvision.review.dto.Dtos.DecisionRequest;
import com.medvision.review.dto.Dtos.ReviewStats;
import com.medvision.review.entity.Enums.DecisionType;
import com.medvision.review.entity.Enums.ModelName;
import com.medvision.review.entity.Enums.TaskStatus;
import com.medvision.review.entity.ReviewDecision;
import com.medvision.review.entity.ReviewTask;
import com.medvision.review.repository.Repositories.TaskRepository;
import io.micrometer.core.instrument.MeterRegistry;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import javax.imageio.ImageIO;
import java.io.ByteArrayInputStream;
import java.time.Duration;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;
import java.util.UUID;
import java.util.stream.Collectors;

/** UC8 à UC13 : file de revue, prise en charge, décision et statistiques (diagramme SD3). */
@Service
public class ReviewService {
    private final TaskRepository tasks;
    private final Clients.SegmentationClient segmentation;
    private final Clients.ExamClient exams;
    private final MinioStorage storage;
    private final OutboxWriter outbox;
    private final MeterRegistry meters;
    private final double highBelow;

    public ReviewService(TaskRepository tasks, Clients.SegmentationClient segmentation, Clients.ExamClient exams,
                         MinioStorage storage, OutboxWriter outbox, MeterRegistry meters,
                         @Value("${medvision.review.high-priority-below-dice:0.70}") double highBelow) {
        this.tasks = tasks;
        this.segmentation = segmentation;
        this.exams = exams;
        this.storage = storage;
        this.outbox = outbox;
        this.meters = meters;
        this.highBelow = highBelow;
    }

    /** Une seule tâche par job (idempotent même si l'événement est rejoué). */
    @Transactional
    public ReviewTask createFor(UUID examId, UUID jobId, Double interModelDice) {
        return tasks.findByJobId(jobId).orElseGet(() -> tasks.save(new ReviewTask(examId, jobId, interModelDice, highBelow)));
    }

    @Transactional(readOnly = true)
    public ReviewTask get(UUID id) {
        ReviewTask t = tasks.findById(id).orElseThrow(() -> ApiException.notFound("Tâche de revue " + id));
        t.getAudit().size();
        return t;
    }

    @Transactional
    public ReviewTask claim(UUID id, String user) {
        ReviewTask t = get(id);
        t.claim(user);
        return tasks.saveAndFlush(t);
    }

    @Transactional
    public ReviewTask release(UUID id, String user) {
        ReviewTask t = get(id);
        t.release(user);
        return tasks.saveAndFlush(t);
    }

    @Transactional
    public ReviewTask decide(UUID id, DecisionRequest req, byte[] correctedMask, String user) {
        ReviewTask t = get(id);
        if (!Objects.equals(t.getVersion(), req.version())) {
            throw ApiException.conflict("stale-version", "La tâche a été modifiée (version " + t.getVersion() + ")");
        }
        DecisionType d = req.decision();
        if (d == DecisionType.REJECTED && (req.comment() == null || req.comment().isBlank())) {
            throw ApiException.badRequest("comment-required", "Un commentaire est obligatoire pour un rejet");
        }
        if (d != DecisionType.REJECTED && req.chosenModel() == null) {
            throw ApiException.badRequest("model-required", "Indiquer le masque (modèle) retenu ou corrigé");
        }
        if (d == DecisionType.CORRECTED && (correctedMask == null || correctedMask.length == 0)) {
            throw ApiException.badRequest("mask-required", "Le masque corrigé (PNG) est obligatoire");
        }
        UUID chosenResult = null;
        if (req.chosenModel() != null) {
            var p = segmentation.prediction(t.getJobId());
            chosenResult = p.results().stream().filter(r -> r.model().equals(req.chosenModel().name())).findFirst()
                    .map(Clients.Result::resultId)
                    .orElseThrow(() -> ApiException.unprocessable("unknown-model", "Aucun masque " + req.chosenModel() + " pour ce job"));
        }
        String key = null;
        if (d == DecisionType.CORRECTED) {
            var loc = exams.location(t.getExamId());
            var img = readPng(correctedMask);
            if (img.getWidth() != loc.width() || img.getHeight() != loc.height()) {
                throw ApiException.unprocessable("mask-size", "Le masque corrigé doit mesurer " + loc.width() + " x " + loc.height() + " px");
            }
            key = t.getId() + ".png";
            storage.put(MinioStorage.CORRECTED_MASKS, key, correctedMask, "image/png");
        }
        ReviewDecision decision = new ReviewDecision(t, d, req.chosenModel(), chosenResult, key, req.comment(), user);
        t.decide(decision, user);
        Map<String, Object> payload = new HashMap<>();
        payload.put("taskId", t.getId().toString());
        payload.put("jobId", t.getJobId().toString());
        payload.put("examId", t.getExamId().toString());
        payload.put("decision", d.name());
        payload.put("chosenModel", req.chosenModel() == null ? null : req.chosenModel().name());
        payload.put("chosenResultId", chosenResult == null ? null : chosenResult.toString());
        payload.put("correctedMaskObjectKey", key);
        payload.put("reviewer", user);
        payload.put("decidedAt", decision.getDecidedAt().toString());
        outbox.write(Events.REVIEW_COMPLETED, "ReviewTask", t.getId(), payload);
        meters.counter("medvision_review_decisions_total", "decision", d.name(),
                "model", req.chosenModel() == null ? "NONE" : req.chosenModel().name()).increment();
        return tasks.saveAndFlush(t);
    }

    private static java.awt.image.BufferedImage readPng(byte[] data) {
        try {
            var img = ImageIO.read(new ByteArrayInputStream(data));
            if (img == null || (data[0] & 0xff) != 0x89) throw new IllegalArgumentException();
            return img;
        } catch (Exception e) {
            throw ApiException.unprocessable("invalid-mask", "Le masque corrigé doit être un PNG lisible");
        }
    }

    @Transactional(readOnly = true)
    public ReviewStats stats() {
        var all = tasks.findAll();
        Map<String, Long> byModel = all.stream().filter(t -> t.getDecision() != null && t.getDecision().getChosenModel() != null)
                .collect(Collectors.groupingBy(t -> t.getDecision().getChosenModel().name(), TreeMap::new, Collectors.counting()));
        var minutes = all.stream().filter(t -> t.getDecision() != null && t.getClaimedAt() != null)
                .mapToDouble(t -> Duration.between(t.getClaimedAt(), t.getDecision().getDecidedAt()).toSeconds() / 60.0).average();
        java.util.function.Function<DecisionType, Long> count = d ->
                all.stream().filter(t -> t.getDecision() != null && t.getDecision().getDecision() == d).count();
        return new ReviewStats(all.size(), all.stream().filter(t -> t.getStatus() == TaskStatus.TODO).count(),
                all.stream().filter(t -> t.getStatus() == TaskStatus.IN_PROGRESS).count(),
                count.apply(DecisionType.VALIDATED), count.apply(DecisionType.CORRECTED), count.apply(DecisionType.REJECTED),
                byModel, minutes.isPresent() ? minutes.getAsDouble() : null);
    }

    public static ModelName parseModel(String m) {
        return ModelName.valueOf(m);
    }
}
