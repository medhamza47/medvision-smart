package com.medvision.segmentation.web;

import com.medvision.common.security.BearerRelay;
import com.medvision.common.storage.MinioStorage;
import com.medvision.common.web.ApiException;
import com.medvision.segmentation.client.AiInferenceClient;
import com.medvision.segmentation.dto.Dtos.FeedbackDto;
import com.medvision.segmentation.dto.Dtos.PredictionRequest;
import com.medvision.segmentation.dto.Dtos.PredictionResponse;
import com.medvision.segmentation.dto.Dtos.PresignedUrlResponse;
import com.medvision.segmentation.entity.Enums.JobStatus;
import com.medvision.segmentation.entity.Enums.JobTrigger;
import com.medvision.segmentation.entity.Enums.ModelName;
import com.medvision.segmentation.repository.Repositories.FeedbackRepository;
import com.medvision.segmentation.repository.Repositories.JobRepository;
import com.medvision.segmentation.service.SegmentationService;
import io.swagger.v3.oas.annotations.Operation;
import jakarta.validation.Valid;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.domain.Sort;
import org.springframework.data.web.PageableDefault;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.support.ServletUriComponentsBuilder;

import java.util.List;
import java.util.Map;
import java.util.UUID;

/** Catalogue d'API segmentation-service (Sprint 2, §7.2). */
@RestController
@RequestMapping("/api")
public class PredictionController {
    private final SegmentationService service;
    private final JobRepository jobs;
    private final FeedbackRepository feedback;
    private final PredictionMapper mapper;
    private final MinioStorage storage;
    private final AiInferenceClient ai;
    private volatile Map<String, Object> modelsCache;
    private volatile long modelsCachedAt;

    public PredictionController(SegmentationService service, JobRepository jobs, FeedbackRepository feedback,
                                PredictionMapper mapper, MinioStorage storage, AiInferenceClient ai) {
        this.service = service;
        this.jobs = jobs;
        this.feedback = feedback;
        this.mapper = mapper;
        this.storage = storage;
        this.ai = ai;
    }

    @Operation(summary = "UC5 — segmentation comparative U-Net / U-Net++")
    @PostMapping("/predictions")
    @PreAuthorize("hasAnyRole('OPERATEUR','RADIOLOGUE','DATA_SCIENTIST','ADMIN')")
    public ResponseEntity<PredictionResponse> predict(@Valid @RequestBody PredictionRequest req) {
        var job = service.segment(req.examId(), req.models(), JobTrigger.MANUAL, BearerRelay.currentUser());
        var uri = ServletUriComponentsBuilder.fromCurrentRequest().path("/{id}").buildAndExpand(job.getId()).toUri();
        return ResponseEntity.created(uri).body(mapper.toResponse(job));
    }

    @GetMapping("/predictions/{id}")
    public PredictionResponse get(@PathVariable UUID id) {
        return mapper.toResponse(service.get(id));
    }

    @GetMapping("/predictions")
    @Transactional(readOnly = true)
    public Page<PredictionResponse> list(@RequestParam(required = false) UUID examId, @RequestParam(required = false) JobStatus status,
                                         @PageableDefault(sort = "createdAt", direction = Sort.Direction.DESC) Pageable pageable) {
        return jobs.search(examId, status, pageable).map(mapper::toResponse);
    }

    @GetMapping("/predictions/{id}/masks/{model}/url")
    public PresignedUrlResponse maskUrl(@PathVariable UUID id, @PathVariable ModelName model) {
        var r = service.get(id).getResults().stream().filter(x -> x.getModelName() == model).findFirst()
                .orElseThrow(() -> ApiException.notFound("Masque " + model + " du job " + id));
        var u = storage.presign(MinioStorage.MASKS, r.getMaskObjectKey());
        return new PresignedUrlResponse(u.url(), u.expiresAt());
    }

    @PostMapping("/predictions/{id}/retry")
    @PreAuthorize("hasAnyRole('OPERATEUR','ADMIN')")
    public ResponseEntity<PredictionResponse> retry(@PathVariable UUID id) {
        var job = service.retry(id, BearerRelay.currentUser());
        return ResponseEntity.status(201).body(mapper.toResponse(job));
    }

    @GetMapping("/models")
    public Map<String, Object> models() {
        if (modelsCache == null || System.currentTimeMillis() - modelsCachedAt > 60_000) {
            try {
                modelsCache = ai.models();
                modelsCachedAt = System.currentTimeMillis();
            } catch (AiInferenceClient.AiUnavailableException e) {
                if (modelsCache == null) {
                    throw ApiException.unavailable("ai-unavailable", "Catalogue des modèles indisponible");
                }
            }
        }
        return modelsCache;
    }

    @GetMapping("/models/stats")
    @PreAuthorize("hasAnyRole('RADIOLOGUE','DATA_SCIENTIST','ADMIN')")
    public List<FeedbackDto> stats() {
        return feedback.findAll().stream().map(f -> new FeedbackDto(f.getModelName(), f.getModelVersion(),
                f.getValidatedCount(), f.getCorrectedCount(), f.getRejectedCount(), f.acceptanceRate())).toList();
    }
}
