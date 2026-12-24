package com.medvision.examimage.config;

import com.medvision.common.storage.MinioStorage;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.stereotype.Component;

@Component
class StorageInit {
    private static final Logger log = LoggerFactory.getLogger(StorageInit.class);
    private final MinioStorage storage;

    StorageInit(MinioStorage storage) {
        this.storage = storage;
    }

    @EventListener(ApplicationReadyEvent.class)
    void buckets() {
        try {
            storage.ensureBucket(MinioStorage.IMAGES);
            storage.ensureBucket(MinioStorage.REFERENCE_MASKS);
        } catch (Exception e) {
            log.warn("MinIO indisponible au démarrage : {}", e.getMessage());
        }
    }
}
