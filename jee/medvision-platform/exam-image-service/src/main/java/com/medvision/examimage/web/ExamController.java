package com.medvision.examimage.web;

import com.medvision.common.security.BearerRelay;
import com.medvision.common.web.ApiException;
import com.medvision.examimage.dto.Dtos.ExamCreateRequest;
import com.medvision.examimage.dto.Dtos.ExamResponse;
import com.medvision.examimage.dto.Dtos.ExamSummary;
import com.medvision.examimage.dto.Dtos.PresignedUrlResponse;
import com.medvision.examimage.dto.Dtos.StatusChange;
import com.medvision.examimage.entity.ExamStatus;
import com.medvision.examimage.entity.ReferenceCategory;
import com.medvision.examimage.mapper.ExamMapper;
import com.medvision.examimage.service.ExamService;
import io.swagger.v3.oas.annotations.Operation;
import jakarta.validation.Valid;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.domain.Sort;
import org.springframework.data.web.PageableDefault;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RequestPart;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.servlet.support.ServletUriComponentsBuilder;

import java.io.IOException;
import java.util.List;
import java.util.UUID;

/** Catalogue d'API exam-image-service (Sprint 2, §7.1). */
@RestController
@RequestMapping("/api")
public class ExamController {
    private final ExamService service;
    private final ExamMapper mapper;

    public ExamController(ExamService service, ExamMapper mapper) {
        this.service = service;
        this.mapper = mapper;
    }

    @Operation(summary = "UC2 — importer un examen (image + métadonnées fictives)")
    @PostMapping(value = "/exams", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    @PreAuthorize("hasAnyRole('OPERATEUR','RADIOLOGUE','ADMIN')")
    public ResponseEntity<ExamResponse> create(@RequestPart("file") MultipartFile file,
                                               @Valid @RequestPart("metadata") ExamCreateRequest metadata) throws IOException {
        var exam = service.create(file.getBytes(), metadata, BearerRelay.currentUser());
        var location = ServletUriComponentsBuilder.fromCurrentRequest().path("/{id}").buildAndExpand(exam.getId()).toUri();
        return ResponseEntity.created(location).body(mapper.toResponse(exam));
    }

    @GetMapping("/exams")
    public Page<ExamSummary> list(@RequestParam(required = false) ExamStatus status,
                                  @RequestParam(required = false) ReferenceCategory category,
                                  @PageableDefault(size = 20, sort = "createdAt", direction = Sort.Direction.DESC) Pageable pageable) {
        return service.search(status, category, pageable).map(mapper::toSummary);
    }

    @GetMapping({"/exams/{id}", "/observations/{id}"})
    public ExamResponse get(@PathVariable UUID id) {
        return mapper.toResponse(service.get(id));
    }

    @GetMapping("/exams/{id}/image-url")
    public PresignedUrlResponse imageUrl(@PathVariable UUID id) {
        var u = service.imageUrl(id);
        return new PresignedUrlResponse(u.url(), u.expiresAt());
    }

    @GetMapping("/exams/{id}/reference-mask-url")
    public PresignedUrlResponse referenceMaskUrl(@PathVariable UUID id) {
        var u = service.referenceMaskUrl(id);
        return new PresignedUrlResponse(u.url(), u.expiresAt());
    }

    @GetMapping("/exams/{id}/history")
    public List<StatusChange> history(@PathVariable UUID id) {
        return service.get(id).getHistory().stream().map(mapper::toChange).toList();
    }

    @DeleteMapping("/exams/{id}")
    @PreAuthorize("hasRole('ADMIN')")
    public ResponseEntity<Void> delete(@PathVariable UUID id) {
        service.delete(id);
        return ResponseEntity.noContent().build();
    }

    static void requireNonEmpty(MultipartFile f) {
        if (f == null || f.isEmpty()) {
            throw ApiException.badRequest("empty-file", "Fichier manquant");
        }
    }
}
