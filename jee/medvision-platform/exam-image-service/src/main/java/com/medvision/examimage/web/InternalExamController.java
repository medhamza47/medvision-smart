package com.medvision.examimage.web;

import com.medvision.examimage.dto.Dtos.ImageLocation;
import com.medvision.examimage.service.ExamService;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RestController;

import java.util.UUID;

/** Endpoint interne (non routé par la passerelle) appelé par OpenFeign depuis les autres services. */
@RestController
public class InternalExamController {
    private final ExamService service;

    public InternalExamController(ExamService service) {
        this.service = service;
    }

    @GetMapping("/internal/exams/{id}/image-location")
    public ImageLocation location(@PathVariable UUID id) {
        return service.location(id);
    }
}
