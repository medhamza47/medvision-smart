package com.medvision.segmentation.config;

import com.medvision.common.storage.MinioStorage;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.stereotype.Component;

@Component
class StorageInit {
    private final MinioStorage storage;

    StorageInit(MinioStorage storage) {
        this.storage = storage;
    }

    @EventListener(ApplicationReadyEvent.class)
    void buckets() {
        try {
            storage.ensureBucket(MinioStorage.MASKS);
        } catch (Exception ignored) {
            // MinIO pas encore prêt : le bucket sera créé à la première écriture
        }
    }
}
