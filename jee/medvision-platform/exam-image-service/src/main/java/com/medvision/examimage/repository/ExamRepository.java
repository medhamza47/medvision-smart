package com.medvision.examimage.repository;

import com.medvision.examimage.entity.Exam;
import com.medvision.examimage.entity.ExamStatus;
import com.medvision.examimage.entity.ReferenceCategory;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

import java.util.UUID;

public interface ExamRepository extends JpaRepository<Exam, UUID> {
    @Query("select e from Exam e where (:status is null or e.status = :status) and (:category is null or e.referenceCategory = :category)")
    Page<Exam> search(@Param("status") ExamStatus status, @Param("category") ReferenceCategory category, Pageable pageable);

    @Query(value = "select nextval('exam_code_seq')", nativeQuery = true)
    long nextCode();
}
