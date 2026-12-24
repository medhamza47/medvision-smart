package com.medvision.segmentation.entity;

import com.medvision.segmentation.entity.Enums.JobStatus;
import com.medvision.segmentation.entity.Enums.JobTrigger;
import com.medvision.segmentation.entity.Enums.ModelName;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;

class SegmentationJobTest {
    private SegmentationJob job() {
        return new SegmentationJob(UUID.randomUUID(), List.of(ModelName.UNET, ModelName.UNETPP), JobTrigger.MANUAL, "op", null);
    }

    private SegmentationResult result(SegmentationJob j, ModelName m) {
        return new SegmentationResult(j, m, "v1", 0.5, "k", 12.3, 100, 0.01, 0.9, 1, 0.8, 0.67);
    }

    @Test
    void statusDependsOnNumberOfSuccessfulModels() {
        SegmentationJob all = job();
        all.getResults().add(result(all, ModelName.UNET));
        all.getResults().add(result(all, ModelName.UNETPP));
        all.finish(0.91, null, null);
        assertThat(all.getStatus()).isEqualTo(JobStatus.COMPLETED);
        assertThat(all.getInterModelDice()).isEqualTo(0.91);

        SegmentationJob partial = job();
        partial.getResults().add(result(partial, ModelName.UNET));
        partial.finish(null, "AI_UNAVAILABLE", "timeout");
        assertThat(partial.getStatus()).isEqualTo(JobStatus.PARTIAL);

        SegmentationJob failed = job();
        failed.finish(null, "AI_UNAVAILABLE", "x".repeat(800));
        assertThat(failed.getStatus()).isEqualTo(JobStatus.FAILED);
        assertThat(failed.getErrorMessage()).hasSize(500);
    }

    @Test
    void requestedModelsRoundTrip() {
        assertThat(job().models()).containsExactly(ModelName.UNET, ModelName.UNETPP);
    }
}
