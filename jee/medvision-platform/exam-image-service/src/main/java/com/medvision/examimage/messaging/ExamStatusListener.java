package com.medvision.examimage.messaging;

import com.medvision.common.events.EventEnvelope;
import com.medvision.common.events.Events;
import com.medvision.common.messaging.Idempotency;
import com.medvision.common.messaging.RabbitTopology;
import com.medvision.examimage.entity.ExamStatus;
import com.medvision.examimage.repository.ExamRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.amqp.core.Declarables;
import org.springframework.amqp.rabbit.annotation.RabbitListener;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

/**
 * Machine à états de l'examen pilotée par les événements. UNE seule file ordonnée reçoit tous les
 * événements qui modifient le statut, pour éviter qu'un « completed » soit traité avant un « requested ».
 */
@Component
public class ExamStatusListener {
    public static final String QUEUE = "exam.status.q";
    private static final Logger log = LoggerFactory.getLogger(ExamStatusListener.class);
    private final ExamRepository exams;
    private final Idempotency idempotency;

    public ExamStatusListener(ExamRepository exams, Idempotency idempotency) {
        this.exams = exams;
        this.idempotency = idempotency;
    }

    @Configuration
    static class Topology {
        @Bean
        Declarables examQueues() {
            return RabbitTopology.queues(QUEUE, Events.SEGMENTATION_REQUESTED, QUEUE, Events.SEGMENTATION_COMPLETED,
                    QUEUE, Events.SEGMENTATION_FAILED, QUEUE, Events.REVIEW_COMPLETED);
        }
    }

    @RabbitListener(queues = QUEUE, concurrency = "1")
    @Transactional
    public void on(EventEnvelope ev) {
        if (!idempotency.firstTime(ev.eventId(), "exam-image-service")) {
            return;
        }
        var id = ev.uuid("examId");
        var exam = exams.findById(id).orElse(null);
        if (exam == null) {
            log.warn("Événement {} pour un examen inconnu {}", ev.eventType(), id);
            return;
        }
        switch (ev.eventType()) {
            case Events.SEGMENTATION_REQUESTED -> exam.changeStatus(ExamStatus.SEGMENTING, "segmentation demandée", ev.eventId());
            case Events.SEGMENTATION_COMPLETED -> {
                exam.changeStatus(ExamStatus.SEGMENTING, "segmentation demandée", ev.eventId());
                exam.changeStatus(ExamStatus.SEGMENTED, "segmentation terminée (" + ev.str("status") + ")", ev.eventId());
                exam.changeStatus(ExamStatus.IN_REVIEW, "tâche de revue créée", ev.eventId());
            }
            case Events.SEGMENTATION_FAILED -> exam.changeStatus(exam.statusBeforeSegmenting(),
                    "échec de la segmentation : " + ev.str("errorCode"), ev.eventId());
            case Events.REVIEW_COMPLETED -> exam.changeStatus("REJECTED".equals(ev.str("decision")) ? ExamStatus.REJECTED
                    : ExamStatus.VALIDATED, "revue : " + ev.str("decision") + " par " + ev.str("reviewer"), ev.eventId());
            default -> log.debug("Événement ignoré : {}", ev.eventType());
        }
    }
}
