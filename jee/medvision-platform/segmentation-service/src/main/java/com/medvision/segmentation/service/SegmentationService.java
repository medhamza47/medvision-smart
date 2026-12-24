package com.medvision.segmentation.service;

import com.medvision.common.events.Events;
import com.medvision.common.outbox.OutboxWriter;
import com.medvision.common.storage.MaskUtils;
import com.medvision.common.storage.MinioStorage;
import com.medvision.common.web.ApiException;
import com.medvision.segmentation.client.AiInferenceClient;
import com.medvision.segmentation.client.AiInferenceClient.AiUnavailableException;
import com.medvision.segmentation.client.ExamClient;
import com.medvision.segmentation.entity.Enums.JobStatus;
import com.medvision.segmentation.entity.Enums.JobTrigger;
import com.medvision.segmentation.entity.Enums.ModelName;
import com.medvision.segmentation.entity.SegmentationJob;
import com.medvision.segmentation.entity.SegmentationResult;
import com.medvision.segmentation.repository.Repositories.JobRepository;
import feign.FeignException;
import io.micrometer.core.instrument.MeterRegistry;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.util.ArrayList;
import java.util.Base64;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * UC5 — segmentation comparative (diagramme SD2). Les appels à l'IA se font HORS transaction :
 * transaction 1 = job RUNNING + segmentation.requested ; transaction 2 = résultats + completed/failed.
 */
@Service
public class SegmentationService {
    private final JobRepository jobs;
    private final ExamClient examClient;
    private final AiInferenceClient ai;
    private final MinioStorage storage;
    private final OutboxWriter outbox;
    private final TransactionTemplate tx;
    private final MeterRegistry meters;

    public SegmentationService(JobRepository jobs, ExamClient examClient, AiInferenceClient ai, MinioStorage storage,
                               OutboxWriter outbox, PlatformTransactionManager tm, MeterRegistry meters) {
        this.jobs = jobs;
        this.examClient = examClient;
        this.ai = ai;
        this.storage = storage;
        this.outbox = outbox;
        this.tx = new TransactionTemplate(tm);
        this.meters = meters;
    }

    public SegmentationJob segment(UUID examId, List<ModelName> models, JobTrigger trigger, String user) {
        ExamClient.ImageLocation loc;
        try {
            loc = examClient.location(examId);
        } catch (FeignException.NotFound e) {
            throw ApiException.notFound("Examen " + examId);
        } catch (FeignException e) {
            throw ApiException.unavailable("exam-service-unavailable", "Service des examens indisponible");
        }
        List<ModelName> distinct = models.stream().distinct().toList();
        SegmentationJob job = tx.execute(s -> {
            if (jobs.existsByExamIdAndStatus(examId, JobStatus.RUNNING)) {
                throw ApiException.conflict("job-running", "Une segmentation est déjà en cours pour cet examen");
            }
            SegmentationJob j = jobs.save(new SegmentationJob(examId, distinct, trigger, user, null));
            outbox.write(Events.SEGMENTATION_REQUESTED, "SegmentationJob", j.getId(),
                    Map.of("jobId", j.getId().toString(), "examId", examId.toString(),
                           "models", distinct.stream().map(Enum::name).toList(), "requestedBy", user));
            return j;
        });
        byte[] image = storage.get(loc.bucket(), loc.objectKey());
        boolean[] reference = loc.referenceMaskKey() == null ? null
                : MaskUtils.decode(storage.get(loc.referenceMaskBucket(), loc.referenceMaskKey()), loc.width(), loc.height());
        Map<ModelName, boolean[]> masks = new EnumMap<>(ModelName.class);
        List<SegmentationResult> results = new ArrayList<>();
        String errorCode = null, errorMessage = null;
        for (ModelName model : distinct) {
            try {
                var p = ai.predict(model.aiName, image, loc.objectKey());
                byte[] png = Base64.getDecoder().decode(p.maskPngBase64());
                boolean[] mask = MaskUtils.decode(png, loc.width(), loc.height());
                String key = job.getId() + "/" + model.aiName + ".png";
                storage.put(MinioStorage.MASKS, key, png, "image/png");
                Double dice = reference == null ? null : MaskUtils.dice(mask, reference);
                Double iou = reference == null ? null : MaskUtils.iou(mask, reference);
                int area = MaskUtils.area(mask);
                results.add(new SegmentationResult(job, model, p.version(), p.threshold(), key, p.latencyMs(), area,
                        (double) area / mask.length, p.meanProb(), MaskUtils.components(mask, loc.width(), loc.height()), dice, iou));
                masks.put(model, mask);
                meters.counter("medvision_predictions_total", "model", model.name()).increment();
            } catch (AiUnavailableException e) {
                errorCode = "AI_UNAVAILABLE"; errorMessage = e.getMessage();
            } catch (Exception e) {
                errorCode = "PREDICTION_ERROR"; errorMessage = e.getMessage();
            }
        }
        Double inter = masks.size() == 2 ? MaskUtils.dice(masks.get(ModelName.UNET), masks.get(ModelName.UNETPP)) : null;
        final String code = errorCode, message = errorMessage;
        SegmentationJob done = tx.execute(s -> {
            SegmentationJob j = jobs.findById(job.getId()).orElseThrow();
            for (SegmentationResult r : results) {
                j.getResults().add(new SegmentationResult(j, r.getModelName(), r.getModelVersion(), r.getThreshold(),
                        r.getMaskObjectKey(), r.getLatencyMs(), r.getLesionAreaPx(), r.getLesionRatio(), r.getMeanConfidence(),
                        r.getComponentCount(), r.getDiceVsReference(), r.getIouVsReference()));
            }
            j.finish(inter, code, message);
            if (j.getStatus() == JobStatus.FAILED) {
                outbox.write(Events.SEGMENTATION_FAILED, "SegmentationJob", j.getId(), Map.of("jobId", j.getId().toString(),
                        "examId", examId.toString(), "errorCode", code, "errorMessage", String.valueOf(message)));
            } else {
                outbox.write(Events.SEGMENTATION_COMPLETED, "SegmentationJob", j.getId(), completedPayload(j));
            }
            return jobs.save(j);
        });
        if (done.getStatus() == JobStatus.FAILED) {
            throw ApiException.unavailable("ai-unavailable",
                    "Service d'IA indisponible, réessayez (job " + done.getId() + ", " + code + ")");
        }
        return done;
    }

    private static Map<String, Object> completedPayload(SegmentationJob j) {
        Map<String, Object> p = new HashMap<>();
        p.put("jobId", j.getId().toString());
        p.put("examId", j.getExamId().toString());
        p.put("status", j.getStatus().name());
        p.put("interModelDice", j.getInterModelDice());
        p.put("results", j.getResults().stream().map(r -> {
            Map<String, Object> m = new HashMap<>();
            m.put("resultId", r.getId().toString());
            m.put("model", r.getModelName().name());
            m.put("modelVersion", r.getModelVersion());
            m.put("maskObjectKey", r.getMaskObjectKey());
            m.put("lesionRatio", r.getLesionRatio());
            m.put("meanConfidence", r.getMeanConfidence());
            m.put("latencyMs", r.getLatencyMs());
            m.put("diceVsReference", r.getDiceVsReference());
            return m;
        }).toList());
        return p;
    }

    public SegmentationJob get(UUID id) {
        return tx.execute(s -> {
            var j = jobs.findById(id).orElseThrow(() -> ApiException.notFound("Prédiction " + id));
            j.getResults().size();
            return j;
        });
    }

    public SegmentationJob retry(UUID id, String user) {
        SegmentationJob j = get(id);
        if (j.getStatus() != JobStatus.FAILED && j.getStatus() != JobStatus.PARTIAL) {
            throw ApiException.conflict("job-not-failed", "Seul un job FAILED ou PARTIAL peut être relancé");
        }
        return segment(j.getExamId(), j.models(), JobTrigger.MANUAL, user);
    }
}
