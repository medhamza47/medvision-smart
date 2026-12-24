package com.medvision.review.client;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.medvision.common.security.BearerRelay;
import feign.RequestInterceptor;
import org.springframework.cloud.openfeign.FeignClient;
import org.springframework.context.annotation.Bean;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;

import java.time.Instant;
import java.util.List;
import java.util.UUID;

/** Appels OpenFeign : lecture des résultats (segmentation-service) et de l'image (exam-image-service). */
public final class Clients {
    private Clients() {
    }

    public static class Relay {
        @Bean
        RequestInterceptor bearerRelay() {
            return t -> BearerRelay.currentToken().ifPresent(tok -> t.header("Authorization", "Bearer " + tok));
        }
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record Result(UUID resultId, String model, String modelVersion, double threshold, double latencyMs,
                         double lesionRatio, double meanConfidence, int componentCount, Double diceVsReference, Double iouVsReference) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record Prediction(UUID id, UUID examId, String status, Double interModelDice, List<Result> results) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record Url(String url, Instant expiresAt) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record ImageLocation(UUID examId, String bucket, String objectKey, int width, int height,
                                String referenceMaskBucket, String referenceMaskKey, String status) {
    }

    @FeignClient(name = "segmentation-service", configuration = Relay.class)
    public interface SegmentationClient {
        @GetMapping("/api/predictions/{id}")
        Prediction prediction(@PathVariable("id") UUID id);

        @GetMapping("/api/predictions/{id}/masks/{model}/url")
        Url maskUrl(@PathVariable("id") UUID id, @PathVariable("model") String model);
    }

    @FeignClient(name = "exam-image-service", configuration = Relay.class)
    public interface ExamClient {
        @GetMapping("/internal/exams/{id}/image-location")
        ImageLocation location(@PathVariable("id") UUID id);

        @GetMapping("/api/exams/{id}/image-url")
        Url imageUrl(@PathVariable("id") UUID id);

        @GetMapping("/api/exams/{id}/reference-mask-url")
        Url referenceMaskUrl(@PathVariable("id") UUID id);
    }
}
