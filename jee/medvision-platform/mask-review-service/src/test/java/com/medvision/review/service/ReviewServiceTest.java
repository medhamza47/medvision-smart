package com.medvision.review.service;

import com.medvision.common.outbox.OutboxWriter;
import com.medvision.common.storage.MinioStorage;
import com.medvision.common.web.ApiException;
import com.medvision.review.client.Clients;
import com.medvision.review.dto.Dtos.DecisionRequest;
import com.medvision.review.entity.Enums.DecisionType;
import com.medvision.review.entity.Enums.ModelName;
import com.medvision.review.entity.ReviewTask;
import com.medvision.review.repository.Repositories.TaskRepository;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.util.List;
import java.util.Optional;
import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/** Règles de décision (UC10/UC11) : commentaire, masque, dimensions, version, événement. */
class ReviewServiceTest {
    TaskRepository tasks = mock(TaskRepository.class);
    Clients.SegmentationClient seg = mock(Clients.SegmentationClient.class);
    Clients.ExamClient exams = mock(Clients.ExamClient.class);
    MinioStorage storage = mock(MinioStorage.class);
    OutboxWriter outbox = mock(OutboxWriter.class);
    ReviewService service;
    ReviewTask task;

    @BeforeEach
    void setUp() {
        service = new ReviewService(tasks, seg, exams, storage, outbox, new SimpleMeterRegistry(), 0.7);
        task = new ReviewTask(UUID.randomUUID(), UUID.randomUUID(), 0.8, 0.7);
        task.claim("radiologue1");
        when(tasks.findById(task.getId())).thenReturn(Optional.of(task));
        when(tasks.saveAndFlush(any())).thenAnswer(i -> i.getArgument(0));
        when(seg.prediction(task.getJobId())).thenReturn(new Clients.Prediction(task.getJobId(), task.getExamId(), "COMPLETED", 0.8,
                List.of(new Clients.Result(UUID.randomUUID(), "UNETPP", "v1", 0.5, 10, 0.1, 0.9, 1, null, null))));
        when(exams.location(task.getExamId())).thenReturn(new Clients.ImageLocation(task.getExamId(), "b", "k", 20, 10, null, null, "IN_REVIEW"));
    }

    private static byte[] png(int w, int h) throws Exception {
        var out = new ByteArrayOutputStream();
        ImageIO.write(new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY), "png", out);
        return out.toByteArray();
    }

    private HttpStatus statusOf(Runnable r) {
        try {
            r.run();
            return HttpStatus.OK;
        } catch (ApiException e) {
            return e.status();
        }
    }

    @Test
    void validationRules() throws Exception {
        long v = task.getVersion();
        assertThat(statusOf(() -> service.decide(task.getId(), new DecisionRequest(DecisionType.REJECTED, null, " ", v), null, "radiologue1")))
                .isEqualTo(HttpStatus.BAD_REQUEST);
        assertThat(statusOf(() -> service.decide(task.getId(), new DecisionRequest(DecisionType.VALIDATED, null, null, v), null, "radiologue1")))
                .isEqualTo(HttpStatus.BAD_REQUEST);
        assertThat(statusOf(() -> service.decide(task.getId(), new DecisionRequest(DecisionType.CORRECTED, ModelName.UNETPP, null, v), null, "radiologue1")))
                .isEqualTo(HttpStatus.BAD_REQUEST);
        byte[] wrong = png(10, 10);
        assertThat(statusOf(() -> service.decide(task.getId(), new DecisionRequest(DecisionType.CORRECTED, ModelName.UNETPP, null, v), wrong, "radiologue1")))
                .isEqualTo(HttpStatus.UNPROCESSABLE_ENTITY);
        assertThat(statusOf(() -> service.decide(task.getId(), new DecisionRequest(DecisionType.VALIDATED, ModelName.UNETPP, null, v + 1), null, "radiologue1")))
                .isEqualTo(HttpStatus.CONFLICT);
        verify(outbox, never()).write(any(), any(), any(), any());
    }

    @Test
    void correctedMaskIsStoredAndEventPublished() throws Exception {
        service.decide(task.getId(), new DecisionRequest(DecisionType.CORRECTED, ModelName.UNETPP, "bord ajusté", task.getVersion()),
                png(20, 10), "radiologue1");
        verify(storage).put(eq(MinioStorage.CORRECTED_MASKS), eq(task.getId() + ".png"), any(), eq("image/png"));
        verify(outbox).write(eq("review.completed"), eq("ReviewTask"), eq(task.getId()), any());
        assertThat(task.getDecision().getDecision()).isEqualTo(DecisionType.CORRECTED);
    }

    @Test
    void unknownModelIs422() {
        assertThatThrownBy(() -> service.decide(task.getId(), new DecisionRequest(DecisionType.VALIDATED, ModelName.UNET, null, task.getVersion()), null, "radiologue1"))
                .extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.UNPROCESSABLE_ENTITY);
    }
}
