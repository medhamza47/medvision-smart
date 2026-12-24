package com.medvision.examimage.web;

import com.medvision.common.security.BearerRelay;
import com.medvision.examimage.dto.Dtos.ImportReport;
import com.medvision.examimage.service.BusiImportService;
import io.swagger.v3.oas.annotations.Operation;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RequestPart;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;

@RestController
public class DataImportController {
    private final BusiImportService service;

    public DataImportController(BusiImportService service) {
        this.service = service;
    }

    @Operation(summary = "UC3 — importer une archive ZIP au format BUSI avec masques de référence")
    @PostMapping(value = "/api/data/import", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    @PreAuthorize("hasAnyRole('DATA_SCIENTIST','ADMIN')")
    @ResponseStatus(HttpStatus.ACCEPTED)
    public ImportReport importArchive(@RequestPart("archive") MultipartFile archive,
                                      @RequestParam(defaultValue = "false") boolean autoSegment) throws IOException {
        ExamController.requireNonEmpty(archive);
        return service.importZip(archive.getBytes(), autoSegment, BearerRelay.currentUser());
    }
}
