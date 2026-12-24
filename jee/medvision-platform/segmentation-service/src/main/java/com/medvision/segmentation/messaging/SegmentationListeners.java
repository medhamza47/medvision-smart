package com.medvision.segmentation.messaging;

import com.medvision.common.events.EventEnvelope;
import com.medvision.common.events.Events;
import com.medvision.common.messaging.Idempotency;
import com.medvision.common.messaging.RabbitTopology;
import com.medvision.segmentation.entity.Enums.JobTrigger;
import com.medvision.segmentation.entity.Enums.ModelName;
import com.medvision.segmentation.entity.ModelFeedbackStat;
import com.medvision.segmentation.repository.Repositories.FeedbackRepository;
import com.medvision.segmentation.repository.Repositories.ResultRepository;
import com.medvision.segmentation.service.SegmentationService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.amqp.core.Declarables;
import org.springframework.amqp.rabbit.annotation.RabbitListener;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.stereotype.Component;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionTemplate;

import java.util.List;
import java.util.UUID;

@Component
public class SegmentationListeners {
    static final String IMPORTED_Q = "segmentation.exam-imported.q";
    static final String REVIEW_Q = "segmentation.review-completed.q";
    private static final Logger log = LoggerFactory.getLogger(SegmentationListeners.class);
    private final SegmentationService service;
    private final Idempotency idempotency;
    private final ResultRepository results;
    private final FeedbackRepository feedback;
    private final TransactionTemplate tx;

    public SegmentationListeners(SegmentationService service, Idempotency idempotency, ResultRepository results,
                                 FeedbackRepository feedback, PlatformTransactionManager tm) {
        this.service = service;
        this.idempotency = idempotency;
        this.results = results;
        this.feedback = feedback;
        this.tx = new TransactionTemplate(tm);
    }

    @Configuration
    static class Topology {
        @Bean
        Declarables segmentationQueues() {
            return RabbitTopology.queues(IMPORTED_Q, Events.EXAM_IMPORTED, REVIEW_Q, Events.REVIEW_COMPLETED);
        }
    }

    /** Segmentation automatique si l'opérateur l'a demandée à l'import. */
    @RabbitListener(queues = IMPORTED_Q)
    public void onExamImported(EventEnvelope ev) {
        Boolean first = tx.execute(s -> idempotency.firstTime(ev.eventId(), "segmentation-auto"));
        if (!Boolean.TRUE.equals(first) || !Boolean.parseBoolean(ev.str("autoSegment"))) {
            return;
        }
        try {
            service.segment(ev.uuid("examId"), List.of(ModelName.UNET, ModelName.UNETPP), JobTrigger.AUTO, "system");
        } catch (Exception e) {
            log.warn("Segmentation automatique de {} impossible : {}", ev.str("examId"), e.getMessage());
        }
    }

    /** Accord humain/modèle : décision du radiologue attribuée au modèle choisi (et à sa version). */
    @RabbitListener(queues = REVIEW_Q)
    @Transactional
    public void onReviewCompleted(EventEnvelope ev) {
        if (!idempotency.firstTime(ev.eventId(), "segmentation-feedback")) {
            return;
        }
        String resultId = ev.str("chosenResultId");
        if (resultId == null) {
            return;
        }
        results.findById(UUID.fromString(resultId)).ifPresent(r -> {
            var key = new ModelFeedbackStat.Key(r.getModelName().name(), r.getModelVersion());
            var stat = feedback.findById(key).orElseGet(() -> new ModelFeedbackStat(r.getModelName().name(), r.getModelVersion()));
            stat.record(ev.str("decision"));
            feedback.save(stat);
        });
    }
}
