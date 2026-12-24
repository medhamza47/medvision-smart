package com.medvision.examimage.web;

import com.medvision.common.security.SecurityCommon;
import com.medvision.common.web.GlobalExceptionHandler;
import com.medvision.examimage.mapper.ExamMapperImpl;
import com.medvision.examimage.service.ExamService;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.context.annotation.Import;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.security.core.authority.SimpleGrantedAuthority;
import org.springframework.test.context.TestPropertySource;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;

import java.util.UUID;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.springframework.security.test.web.servlet.request.SecurityMockMvcRequestPostProcessors.jwt;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/** Matrice des droits (Sprint 1 §11) et validation des DTO, sans base ni MinIO (service simulé). */
@WebMvcTest(ExamController.class)
@Import({SecurityCommon.class, GlobalExceptionHandler.class, ExamMapperImpl.class})
@TestPropertySource(properties = {"medvision.security.jwk-set-uri=http://localhost/jwks", "medvision.security.issuer=http://localhost/realm",
        "spring.cloud.config.enabled=false", "eureka.client.enabled=false"})
class ExamControllerSecurityTest {
    @Autowired
    MockMvc mvc;
    @MockitoBean
    ExamService service;

    private static org.springframework.test.web.servlet.request.RequestPostProcessor as(String role) {
        return jwt().authorities(new SimpleGrantedAuthority("ROLE_" + role));
    }

    private static MockMultipartFile metadata(String json) {
        return new MockMultipartFile("metadata", "", "application/json", json.getBytes());
    }

    @Test
    void anonymousIsRejected() throws Exception {
        mvc.perform(get("/api/exams")).andExpect(status().isUnauthorized());
    }

    @Test
    void radiologistCannotDeleteButAdminCan() throws Exception {
        UUID id = UUID.randomUUID();
        mvc.perform(delete("/api/exams/" + id).with(as("RADIOLOGUE"))).andExpect(status().isForbidden());
        verify(service, never()).delete(any());
        mvc.perform(delete("/api/exams/" + id).with(as("ADMIN"))).andExpect(status().isNoContent());
        verify(service).delete(id);
    }

    @Test
    void dataScientistCannotUploadSingleExam() throws Exception {
        mvc.perform(multipart("/api/exams").file(new MockMultipartFile("file", "x.png", "image/png", new byte[]{1}))
                        .file(metadata("{\"pseudoPatientCode\":\"P-0001\"}")).with(as("DATA_SCIENTIST")))
                .andExpect(status().isForbidden());
    }

    @Test
    void identifyingOrMalformedMetadataIsRejected() throws Exception {
        var file = new MockMultipartFile("file", "x.png", "image/png", new byte[]{1});
        mvc.perform(multipart("/api/exams").file(file).file(metadata("{\"pseudoPatientCode\":\"Fatima\"}")).with(as("OPERATEUR")))
                .andExpect(status().isBadRequest());
        mvc.perform(multipart("/api/exams").file(file).file(metadata("{\"pseudoPatientCode\":\"P-0001\",\"patientName\":\"X\"}"))
                        .with(as("OPERATEUR")))
                .andExpect(status().isBadRequest());
        verify(service, never()).create(any(), any(), any());
    }
}
