package com.medvision.review.web;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.medvision.common.security.BearerRelay;
import com.medvision.common.web.ApiException;
import com.medvision.review.client.Clients;
import com.medvision.review.dto.Dtos.AuditEntryDto;
import com.medvision.review.dto.Dtos.DecisionRequest;
import com.medvision.review.dto.Dtos.MaskView;
import com.medvision.review.dto.Dtos.ReviewDecisionResponse;
import com.medvision.review.dto.Dtos.ReviewStats;
import com.medvision.review.dto.Dtos.ReviewTaskDetail;
import com.medvision.review.dto.Dtos.ReviewTaskSummary;
import com.medvision.review.entity.Enums.Priority;
import com.medvision.review.entity.Enums.TaskStatus;
import com.medvision.review.entity.ReviewTask;
import com.medvision.review.repository.Repositories.TaskRepository;
import com.medvision.review.service.ReviewService;
import feign.FeignException;
import jakarta.validation.Valid;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Pageable;
import org.springframework.data.domain.Sort;
import org.springframework.http.MediaType;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RequestPart;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.util.List;
import java.util.UUID;

/** Catalogue d'API mask-review-service (Sprint 2, §7.3). */
@RestController
@RequestMapping("/api/reviews")
public class ReviewController {
    private final ReviewService service;
    private final TaskRepository tasks;
    private final Clients.SegmentationClient segmentation;
    private final Clients.ExamClient exams;

    public ReviewController(ReviewService service, TaskRepository tasks, Clients.SegmentationClient segmentation,
                            Clients.ExamClient exams) {
        this.service = service;
        this.tasks = tasks;
        this.segmentation = segmentation;
        this.exams = exams;
    }

    static ReviewTaskSummary summary(ReviewTask t) {
        return new ReviewTaskSummary(t.getId(), t.getExamId(), t.getJobId(), t.getStatus(), t.getPriority(),
                t.getInterModelDice(), t.getAssignedTo(), t.getCreatedAt(), t.getVersion());
    }

    static ReviewDecisionResponse decision(ReviewTask t) {
        var d = t.getDecision();
        return d == null ? null : new ReviewDecisionResponse(t.getId(), d.getDecision(), d.getChosenModel(), d.getChosenResultId(),
                d.getCorrectedMaskObjectKey() != null, d.getComment(), d.getReviewer(), d.getDecidedAt());
    }

    @GetMapping
    @PreAuthorize("hasAnyRole('RADIOLOGUE','DATA_SCIENTIST','ADMIN')")
    public Page<ReviewTaskSummary> list(@RequestParam(required = false) TaskStatus status,
                                        @RequestParam(required = false) Priority priority,
                                        @RequestParam(required = false) UUID examId,
                                        @RequestParam(defaultValue = "0") int page, @RequestParam(defaultValue = "20") int size) {
        // tri croissant : "HIGH" < "NORMAL", donc les tâches prioritaires d'abord
        Pageable p = PageRequest.of(page, size, Sort.by(Sort.Order.asc("priority"), Sort.Order.asc("createdAt")));
        return tasks.search(status, priority, examId, p).map(ReviewController::summary);
    }

    @GetMapping("/{id}")
    @PreAuthorize("hasAnyRole('RADIOLOGUE','DATA_SCIENTIST','ADMIN')")
    public ReviewTaskDetail detail(@PathVariable UUID id) {
        ReviewTask t = service.get(id);
        try {
            var pred = segmentation.prediction(t.getJobId());
            var loc = exams.location(t.getExamId());
            List<MaskView> masks = pred.results().stream()
                    .map(r -> new MaskView(r.model(), r, segmentation.maskUrl(t.getJobId(), r.model()).url())).toList();
            String ref = loc.referenceMaskKey() == null ? null : exams.referenceMaskUrl(t.getExamId()).url();
            return new ReviewTaskDetail(summary(t), exams.imageUrl(t.getExamId()).url(), ref, loc.width(), loc.height(),
                    masks, decision(t));
        } catch (FeignException e) {
            throw ApiException.unavailable("dependency-unavailable", "Service de segmentation ou d'examens indisponible");
        }
    }

    @PostMapping("/{id}/claim")
    @PreAuthorize("hasRole('RADIOLOGUE')")
    public ReviewTaskSummary claim(@PathVariable UUID id) {
        return summary(service.claim(id, BearerRelay.currentUser()));
    }

    @PostMapping("/{id}/release")
    @PreAuthorize("hasRole('RADIOLOGUE')")
    public ReviewTaskSummary release(@PathVariable UUID id) {
        return summary(service.release(id, BearerRelay.currentUser()));
    }

    @PostMapping(value = "/{id}/decision", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    @PreAuthorize("hasRole('RADIOLOGUE')")
    public ReviewDecisionResponse decide(@PathVariable UUID id, @Valid @RequestPart("decision") DecisionRequest req,
                                         @RequestPart(value = "correctedMask", required = false) MultipartFile mask) throws IOException {
        byte[] data = mask == null ? null : mask.getBytes();
        return decision(service.decide(id, req, data, BearerRelay.currentUser()));
    }

    @GetMapping("/{id}/history")
    @PreAuthorize("hasAnyRole('RADIOLOGUE','DATA_SCIENTIST','ADMIN')")
    public List<AuditEntryDto> history(@PathVariable UUID id) {
        return service.get(id).getAudit().stream()
                .map(a -> new AuditEntryDto(a.getAction().name(), a.getActor(), a.getDetails(), a.getAt())).toList();
    }

    @GetMapping("/stats")
    @PreAuthorize("hasAnyRole('RADIOLOGUE','DATA_SCIENTIST','ADMIN')")
    public ReviewStats stats() {
        return service.stats();
    }
}
