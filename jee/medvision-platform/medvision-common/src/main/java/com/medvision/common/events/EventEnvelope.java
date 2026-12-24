package com.medvision.common.events;

import java.time.Instant;
import java.util.Map;
import java.util.UUID;

/**
 * Enveloppe commune et versionnée de tous les événements métier (Sprint 2, §8).
 * Seuls des identifiants et des clés d'objet circulent : jamais d'image.
 */
public record EventEnvelope(UUID eventId, String eventType, int version, Instant occurredAt,
                            String producer, String traceId, Map<String, Object> payload) {

    public static EventEnvelope of(String eventType, String producer, String traceId, Map<String, Object> payload) {
        return new EventEnvelope(UUID.randomUUID(), eventType, 1, Instant.now(), producer, traceId, payload);
    }

    public String str(String key) {
        Object v = payload.get(key);
        return v == null ? null : v.toString();
    }

    public UUID uuid(String key) {
        String v = str(key);
        return v == null ? null : UUID.fromString(v);
    }
}
