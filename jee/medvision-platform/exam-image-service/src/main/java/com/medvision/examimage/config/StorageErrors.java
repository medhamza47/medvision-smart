package com.medvision.examimage.config;

import com.medvision.common.storage.MinioStorage;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

/** MinIO indisponible => 503 (la transaction est annulée : aucune ligne en base). */
@RestControllerAdvice
class StorageErrors {
    @ExceptionHandler(MinioStorage.StorageException.class)
    ProblemDetail storage(MinioStorage.StorageException e) {
        ProblemDetail pd = ProblemDetail.forStatusAndDetail(HttpStatus.SERVICE_UNAVAILABLE, e.getMessage());
        pd.setTitle("Stockage indisponible");
        return pd;
    }
}
