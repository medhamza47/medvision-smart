package com.medvision.segmentation.service;

import com.medvision.common.outbox.OutboxWriter;
import com.medvision.common.storage.MaskUtils;
import com.medvision.common.storage.MinioStorage;
import com.medvision.common.web.ApiException;
import com.medvision.segmentation.client.AiInferenceClient;
import com.medvision.segmentation.client.ExamClient;
import com.medvision.segmentation.entity.Enums.JobStatus;
import com.medvision.segmentation.entity.Enums.JobTrigger;
import com.medvision.segmentation.entity.Enums.ModelName;
import com.medvision.segmentation.entity.SegmentationJob;
import com.medvision.segmentation.repository.Repositories.JobRepository;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.http.HttpStatus;
import org.springframework.transaction.support.AbstractPlatformTransactionManager;
import org.springframework.transaction.support.DefaultTransactionStatus;

import java.util.Base64;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/** Scénarios SD2 (nominal) et SD4 (panne de l'IA) avec des dépendances simulées. */
class SegmentationServiceTest {
    static class NoTx extends AbstractPlatformTransactionManager {
        @Override protected Object doGetTransaction() { return new Object(); }
        @Override protected void doBegin(Object t, org.springframework.transaction.TransactionDefinition d) { }
        @Override protected void doCommit(DefaultTransactionStatus s) { }
        @Override protected void doRollback(DefaultTransactionStatus s) { }
    }

    JobRepository jobs = mock(JobRepository.class);
    ExamClient exams = mock(ExamClient.class);
    AiInferenceClient ai = mock(AiInferenceClient.class);
    MinioStorage storage = mock(MinioStorage.class);
    OutboxWriter outbox = mock(OutboxWriter.class);
    Map<UUID, SegmentationJob> db = new HashMap<>();
    SegmentationService service;
    UUID examId = UUID.randomUUID();

    @BeforeEach
    void setUp() {
        service = new SegmentationService(jobs, exams, ai, storage, outbox, new NoTx(), new SimpleMeterRegistry());
        when(exams.location(examId)).thenReturn(new ExamClient.ImageLocation(examId, "exam-images", "img.png", 4, 4,
                "reference-masks", "ref.png", "IMPORTED"));
        when(storage.get("exam-images", "img.png")).thenReturn(new byte[]{1, 2, 3});
        boolean[] ref = new boolean[16];
        ref[0] = ref[1] = ref[4] = ref[5] = true;
        when(storage.get("reference-masks", "ref.png")).thenReturn(MaskUtils.toPng(ref, 4, 4));
        when(jobs.save(any())).thenAnswer(i -> { SegmentationJob j = i.getArgument(0); db.put(j.getId(), j); return j; });
        when(jobs.findById(any())).thenAnswer(i -> Optional.ofNullable(db.get(i.<UUID>getArgument(0))));
    }

    private AiInferenceClient.Prediction prediction(boolean[] mask) {
        return new AiInferenceClient.Prediction("unet", "v1", 0.5, Base64.getEncoder().encodeToString(MaskUtils.toPng(mask, 4, 4)), 0.9, 0.25, 15);
    }

    @Test
    void nominalComputesReferenceDiceAndInterModelDice() {
        boolean[] same = new boolean[16];
        same[0] = same[1] = same[4] = same[5] = true;
        boolean[] half = new boolean[16];
        half[0] = half[1] = true;
        when(ai.predict(eq("unet"), any(), anyString())).thenReturn(prediction(same));
        when(ai.predict(eq("unetpp"), any(), anyString())).thenReturn(prediction(half));
        SegmentationJob job = service.segment(examId, List.of(ModelName.UNET, ModelName.UNETPP), JobTrigger.MANUAL, "op");
        assertThat(job.getStatus()).isEqualTo(JobStatus.COMPLETED);
        assertThat(job.getResults()).hasSize(2);
        assertThat(job.getResults().stream().filter(r -> r.getModelName() == ModelName.UNET).findFirst().orElseThrow()
                .getDiceVsReference()).isEqualTo(1.0);
        assertThat(job.getInterModelDice()).isCloseTo(2.0 * 2 / 6, org.assertj.core.api.Assertions.within(1e-4));
        verify(outbox).write(eq("segmentation.requested"), any(), any(), any());
        verify(outbox).write(eq("segmentation.completed"), any(), any(), any());
    }

    @Test
    void aiDownGivesFailedJob503AndFailedEvent() {
        when(ai.predict(anyString(), any(), anyString())).thenThrow(new AiInferenceClient.AiUnavailableException("connexion refusée"));
        assertThatThrownBy(() -> service.segment(examId, List.of(ModelName.UNET, ModelName.UNETPP), JobTrigger.MANUAL, "op"))
                .isInstanceOf(ApiException.class).extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.SERVICE_UNAVAILABLE);
        assertThat(db.values()).singleElement().extracting(SegmentationJob::getStatus).isEqualTo(JobStatus.FAILED);
        @SuppressWarnings("unchecked")
        ArgumentCaptor<Map<String, Object>> payload = ArgumentCaptor.forClass(Map.class);
        verify(outbox).write(eq("segmentation.failed"), any(), any(), payload.capture());
        assertThat(payload.getValue()).containsEntry("errorCode", "AI_UNAVAILABLE");
    }

    @Test
    void secondRequestWhileRunningIsRejected() {
        when(jobs.existsByExamIdAndStatus(examId, JobStatus.RUNNING)).thenReturn(true);
        assertThatThrownBy(() -> service.segment(examId, List.of(ModelName.UNET), JobTrigger.MANUAL, "op"))
                .extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.CONFLICT);
    }
}
