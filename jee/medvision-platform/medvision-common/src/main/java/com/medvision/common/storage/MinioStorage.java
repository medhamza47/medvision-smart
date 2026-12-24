package com.medvision.common.storage;

import io.minio.BucketExistsArgs;
import io.minio.GetObjectArgs;
import io.minio.GetPresignedObjectUrlArgs;
import io.minio.MakeBucketArgs;
import io.minio.MinioClient;
import io.minio.PutObjectArgs;
import io.minio.RemoveObjectArgs;
import io.minio.http.Method;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.io.ByteArrayInputStream;
import java.time.Duration;
import java.time.Instant;
import java.util.concurrent.TimeUnit;

/**
 * Stockage objet privé. Deux clients : l'un pour lire/écrire sur le réseau interne, l'autre configuré
 * avec l'URL PUBLIQUE pour signer des URL utilisables par le navigateur (5 minutes).
 */
@Component
@org.springframework.boot.autoconfigure.condition.ConditionalOnProperty(name = "medvision.minio.endpoint")
public class MinioStorage {
    public static final String IMAGES = "exam-images";
    public static final String MASKS = "masks";
    public static final String CORRECTED_MASKS = "corrected-masks";
    public static final String REFERENCE_MASKS = "reference-masks";
    public static final Duration URL_TTL = Duration.ofMinutes(5);
    private final MinioClient client;
    private final MinioClient signer;

    public MinioStorage(@Value("${medvision.minio.endpoint}") String endpoint,
                        @Value("${medvision.minio.public-endpoint}") String publicEndpoint,
                        @Value("${medvision.minio.access-key}") String accessKey,
                        @Value("${medvision.minio.secret-key}") String secretKey) {
        this.client = MinioClient.builder().endpoint(endpoint).credentials(accessKey, secretKey).build();
        this.signer = MinioClient.builder().endpoint(publicEndpoint).region("us-east-1").credentials(accessKey, secretKey).build();
    }

    public void ensureBucket(String bucket) {
        try {
            if (!client.bucketExists(BucketExistsArgs.builder().bucket(bucket).build())) {
                client.makeBucket(MakeBucketArgs.builder().bucket(bucket).build());
            }
        } catch (Exception e) {
            throw new StorageException("Bucket " + bucket + " inaccessible", e);
        }
    }

    public void put(String bucket, String key, byte[] data, String contentType) {
        try {
            ensureBucket(bucket);
            client.putObject(PutObjectArgs.builder().bucket(bucket).object(key)
                    .stream(new ByteArrayInputStream(data), data.length, -1).contentType(contentType).build());
        } catch (StorageException e) {
            throw e;
        } catch (Exception e) {
            throw new StorageException("Écriture MinIO impossible", e);
        }
    }

    public byte[] get(String bucket, String key) {
        try (var in = client.getObject(GetObjectArgs.builder().bucket(bucket).object(key).build())) {
            return in.readAllBytes();
        } catch (Exception e) {
            throw new StorageException("Lecture MinIO impossible", e);
        }
    }

    public void delete(String bucket, String key) {
        try {
            client.removeObject(RemoveObjectArgs.builder().bucket(bucket).object(key).build());
        } catch (Exception e) {
            throw new StorageException("Suppression MinIO impossible", e);
        }
    }

    public PresignedUrl presign(String bucket, String key) {
        try {
            String url = signer.getPresignedObjectUrl(GetPresignedObjectUrlArgs.builder().method(Method.GET)
                    .bucket(bucket).object(key).expiry((int) URL_TTL.toSeconds(), TimeUnit.SECONDS).build());
            return new PresignedUrl(url, Instant.now().plus(URL_TTL));
        } catch (Exception e) {
            throw new StorageException("Signature d'URL impossible", e);
        }
    }

    public record PresignedUrl(String url, Instant expiresAt) {
    }

    public static class StorageException extends RuntimeException {
        public StorageException(String m, Throwable c) {
            super(m, c);
        }
    }
}
