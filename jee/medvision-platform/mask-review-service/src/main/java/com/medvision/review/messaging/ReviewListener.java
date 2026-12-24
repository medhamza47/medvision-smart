package com.medvision.review.messaging;

import com.medvision.common.events.EventEnvelope;
import com.medvision.common.events.Events;
import com.medvision.common.messaging.Idempotency;
import com.medvision.common.messaging.RabbitTopology;
import com.medvision.review.service.ReviewService;
import org.springframework.amqp.core.Declarables;
import org.springframework.amqp.rabbit.annotation.RabbitListener;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

/** Création automatique de la tâche de revue à la fin d'une segmentation (BF6). */
@Component
public class ReviewListener {
    static final String QUEUE = "review.segmentation-completed.q";
    private final ReviewService service;
    private final Idempotency idempotency;

    public ReviewListener(ReviewService service, Idempotency idempotency) {
        this.service = service;
        this.idempotency = idempotency;
    }

    @Configuration
    static class Topology {
        @Bean
        Declarables reviewQueues() {
            return RabbitTopology.queues(QUEUE, Events.SEGMENTATION_COMPLETED);
        }
    }

    @RabbitListener(queues = QUEUE)
    @Transactional
    public void onSegmentationCompleted(EventEnvelope ev) {
        if (!idempotency.firstTime(ev.eventId(), "mask-review-service")) {
            return;
        }
        Object d = ev.payload().get("interModelDice");
        service.createFor(ev.uuid("examId"), ev.uuid("jobId"), d == null ? null : ((Number) d).doubleValue());
    }
}
