package com.medvision.common.messaging;

import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Propagation;
import org.springframework.transaction.annotation.Transactional;

import java.util.UUID;

/** À appeler dans la transaction du consommateur : renvoie false si l'événement a déjà été traité. */
@Component
public class Idempotency {
    private final ProcessedEventRepository repository;

    public Idempotency(ProcessedEventRepository repository) {
        this.repository = repository;
    }

    @Transactional(propagation = Propagation.MANDATORY)
    public boolean firstTime(UUID eventId, String consumer) {
        var key = new ProcessedEvent.Key(eventId, consumer);
        if (repository.existsById(key)) {
            return false;
        }
        repository.saveAndFlush(new ProcessedEvent(eventId, consumer));
        return true;
    }
}
