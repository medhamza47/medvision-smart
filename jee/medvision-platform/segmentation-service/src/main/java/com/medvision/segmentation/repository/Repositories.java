package com.medvision.segmentation.repository;

import com.medvision.segmentation.entity.Enums.JobStatus;
import com.medvision.segmentation.entity.ModelFeedbackStat;
import com.medvision.segmentation.entity.SegmentationJob;
import com.medvision.segmentation.entity.SegmentationResult;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

import java.util.UUID;

public final class Repositories {
    private Repositories() {
    }

    public interface JobRepository extends JpaRepository<SegmentationJob, UUID> {
        boolean existsByExamIdAndStatus(UUID examId, JobStatus status);

        @Query("select j from SegmentationJob j where (:examId is null or j.examId = :examId) and (:status is null or j.status = :status)")
        Page<SegmentationJob> search(@Param("examId") UUID examId, @Param("status") JobStatus status, Pageable pageable);
    }

    public interface ResultRepository extends JpaRepository<SegmentationResult, UUID> {
    }

    public interface FeedbackRepository extends JpaRepository<ModelFeedbackStat, ModelFeedbackStat.Key> {
    }
}
