package com.medvision.examimage.entity;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.OneToOne;
import jakarta.persistence.Table;

import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "exam_image")
public class ExamImage {
    @Id
    private UUID id;
    @OneToOne
    @JoinColumn(name = "exam_id", nullable = false, unique = true)
    private Exam exam;
    @Column(name = "object_key", nullable = false)
    private String objectKey;
    @Column(name = "content_type", nullable = false)
    private String contentType;
    private int width;
    private int height;
    @Column(name = "size_bytes")
    private long sizeBytes;
    @org.hibernate.annotations.JdbcTypeCode(org.hibernate.type.SqlTypes.CHAR)
    @Column(nullable = false, unique = true, length = 64)   // CHAR(64) en base
    private String sha256;
    @Column(name = "uploaded_at", nullable = false)
    private Instant uploadedAt = Instant.now();

    protected ExamImage() {
    }

    public ExamImage(Exam exam, String objectKey, String contentType, int width, int height, long sizeBytes, String sha256) {
        this.id = UUID.randomUUID();
        this.exam = exam;
        this.objectKey = objectKey;
        this.contentType = contentType;
        this.width = width;
        this.height = height;
        this.sizeBytes = sizeBytes;
        this.sha256 = sha256;
    }

    public String getObjectKey() { return objectKey; }
    public String getContentType() { return contentType; }
    public int getWidth() { return width; }
    public int getHeight() { return height; }
    public long getSizeBytes() { return sizeBytes; }
    public String getSha256() { return sha256; }
    public Exam getExam() { return exam; }
}
