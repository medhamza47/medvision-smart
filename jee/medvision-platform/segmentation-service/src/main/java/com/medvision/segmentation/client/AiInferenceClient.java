package com.medvision.segmentation.client;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.cloud.client.circuitbreaker.CircuitBreakerFactory;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.MediaType;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.web.client.RestClient;

import java.net.http.HttpClient;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.TimeoutException;

/**
 * Client du service Python ai-inference. Protégé par le disjoncteur Resilience4j « aiInference »
 * (ouverture à 50 % d'échecs sur 20 appels, 30 s ouvert) et par un délai de lecture de 10 s.
 */
@Component
public class AiInferenceClient {
    private final RestClient rest;
    private final CircuitBreakerFactory<?, ?> breakers;
    private final String apiKey;

    public AiInferenceClient(@Value("${medvision.ai.base-url}") String baseUrl, @Value("${medvision.ai.api-key}") String apiKey,
                             CircuitBreakerFactory<?, ?> breakers, RestClient.Builder builder) {
        // HTTP/1.1 explicite : par défaut le client du JDK tente une montée h2c, refusée par uvicorn à chaque appel.
        var http = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).connectTimeout(Duration.ofSeconds(2)).build();
        var factory = new JdkClientHttpRequestFactory(http);
        factory.setReadTimeout(Duration.ofSeconds(10));
        // Builder de Spring (et non RestClient.builder()) : traces Zipkin et métriques http.client.requests des appels à l'IA.
        this.rest = builder.clone().baseUrl(baseUrl).requestFactory(factory).build();
        this.breakers = breakers;
        this.apiKey = apiKey;
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record Prediction(String model, String version, double threshold,
                             @JsonProperty("mask_png_base64") String maskPngBase64,
                             @JsonProperty("mean_prob") double meanProb,
                             @JsonProperty("lesion_ratio") double lesionRatio,
                             @JsonProperty("latency_ms") double latencyMs) {
    }

    public Prediction predict(String model, byte[] image, String filename) {
        return breakers.create("aiInference").run(() -> {
            var body = new LinkedMultiValueMap<String, Object>();
            body.add("file", new ByteArrayResource(image) {
                @Override
                public String getFilename() {
                    return filename;
                }
            });
            return rest.post().uri(u -> u.path("/predict").queryParam("model", model).build())
                    .header("X-API-Key", apiKey).contentType(MediaType.MULTIPART_FORM_DATA).body(body)
                    .retrieve().body(Prediction.class);
        }, t -> {
            throw new AiUnavailableException(t instanceof TimeoutException ? "délai dépassé" : t.getMessage());
        });
    }

    @SuppressWarnings("unchecked")
    public Map<String, Object> models() {
        return breakers.create("aiInference").run(() -> rest.get().uri("/models").retrieve().body(Map.class),
                t -> { throw new AiUnavailableException(t.getMessage()); });
    }

    public static class AiUnavailableException extends RuntimeException {
        public AiUnavailableException(String m) {
            super(m);
        }
    }
}
