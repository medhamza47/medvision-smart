package com.medvision.common.outbox;

import com.medvision.common.events.Events;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.amqp.core.MessageProperties;
import org.springframework.amqp.core.MessageBuilder;
import org.springframework.amqp.rabbit.core.RabbitTemplate;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.nio.charset.StandardCharsets;

/**
 * Relais de l'outbox : publie les événements non publiés puis les marque publiés (au moins une fois).
 * Les consommateurs sont idempotents (table processed_event), donc un doublon éventuel est sans effet.
 */
@Component
@ConditionalOnProperty(name = "medvision.outbox.relay.enabled", havingValue = "true", matchIfMissing = true)
public class OutboxRelay {
    private static final Logger log = LoggerFactory.getLogger(OutboxRelay.class);
    private final OutboxRepository repository;
    private final RabbitTemplate rabbit;

    public OutboxRelay(OutboxRepository repository, RabbitTemplate rabbit) {
        this.repository = repository;
        this.rabbit = rabbit;
    }

    @Scheduled(fixedDelayString = "${medvision.outbox.relay.delay-ms:500}")
    @Transactional
    public void publishPending() {
        for (OutboxEvent e : repository.findTop50ByPublishedAtIsNullOrderByCreatedAtAsc()) {
            try {
                var message = MessageBuilder.withBody(e.getPayload().getBytes(StandardCharsets.UTF_8))
                        .setContentType(MessageProperties.CONTENT_TYPE_JSON)
                        .setMessageId(e.getId().toString())
                        .setHeader("eventType", e.getEventType())
                        .build();
                rabbit.send(Events.EXCHANGE, e.getRoutingKey(), message);
                e.markPublished();
            } catch (Exception ex) {
                log.warn("Publication différée de l'événement {} : {}", e.getId(), ex.getMessage());
                return;   // RabbitMQ indisponible : on réessaiera au prochain passage
            }
        }
    }
}
