package com.medvision.examimage.repository;

import com.medvision.examimage.entity.ExamImage;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.Optional;
import java.util.UUID;

public interface ExamImageRepository extends JpaRepository<ExamImage, UUID> {
    Optional<ExamImage> findBySha256(String sha256);
}
