package com.medvision.segmentation.client;

import com.medvision.common.security.BearerRelay;
import feign.RequestInterceptor;
import org.springframework.cloud.openfeign.FeignClient;
import org.springframework.context.annotation.Bean;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;

import java.util.UUID;

/** Appel synchrone OpenFeign (résolu par Eureka) vers exam-image-service ; le JWT de l'utilisateur est relayé. */
@FeignClient(name = "exam-image-service", configuration = ExamClient.Relay.class)
public interface ExamClient {
    @GetMapping("/internal/exams/{id}/image-location")
    ImageLocation location(@PathVariable("id") UUID id);

    record ImageLocation(UUID examId, String bucket, String objectKey, int width, int height,
                         String referenceMaskBucket, String referenceMaskKey, String status) {
    }

    class Relay {
        @Bean
        RequestInterceptor bearerRelay() {
            return t -> BearerRelay.currentToken().ifPresent(tok -> t.header("Authorization", "Bearer " + tok));
        }
    }
}
