package com.medvision.common.outbox;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.medvision.common.events.EventEnvelope;
import io.micrometer.tracing.Tracer;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Propagation;
import org.springframework.transaction.annotation.Transactional;

import java.util.Map;
import java.util.UUID;

/** Écrit un événement dans l'outbox : DOIT être appelé dans la transaction qui modifie les données. */
@Component
public class OutboxWriter {
    private final OutboxRepository repository;
    private final ObjectMapper mapper;
    private final Tracer tracer;
    private final String producer;

    public OutboxWriter(OutboxRepository repository, ObjectMapper mapper,
                        org.springframework.beans.factory.ObjectProvider<Tracer> tracer,
                        @Value("${spring.application.name}") String producer) {
        this.repository = repository;
        this.mapper = mapper;
        this.tracer = tracer.getIfAvailable(() -> Tracer.NOOP);
        this.producer = producer;
    }

    @Transactional(propagation = Propagation.MANDATORY)
    public EventEnvelope write(String routingKey, String aggregateType, UUID aggregateId, Map<String, Object> payload) {
        var span = tracer.currentSpan();
        String traceId = span == null ? null : span.context().traceId();
        EventEnvelope env = EventEnvelope.of(routingKey, producer, traceId, payload);
        try {
            repository.save(new OutboxEvent(env.eventId(), aggregateType, aggregateId, routingKey, routingKey,
                    mapper.writeValueAsString(env)));
        } catch (JsonProcessingException e) {
            throw new IllegalStateException("Sérialisation de l'événement impossible", e);
        }
        return env;
    }
}
