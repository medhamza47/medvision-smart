package com.medvision.review.repository;

import com.medvision.review.entity.Enums.Priority;
import com.medvision.review.entity.Enums.TaskStatus;
import com.medvision.review.entity.ReviewTask;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

import java.util.Optional;
import java.util.UUID;

public final class Repositories {
    private Repositories() {
    }

    public interface TaskRepository extends JpaRepository<ReviewTask, UUID> {
        boolean existsByJobId(UUID jobId);

        Optional<ReviewTask> findByJobId(UUID jobId);

        @Query("""
                select t from ReviewTask t where (:status is null or t.status = :status)
                and (:priority is null or t.priority = :priority) and (:examId is null or t.examId = :examId)""")
        Page<ReviewTask> search(@Param("status") TaskStatus status, @Param("priority") Priority priority,
                                @Param("examId") UUID examId, Pageable pageable);
    }
}
