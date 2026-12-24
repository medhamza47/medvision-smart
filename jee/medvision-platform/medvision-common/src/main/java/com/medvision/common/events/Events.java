package com.medvision.common.events;

/** Noms de l'exchange, des clés de routage et des files (catalogue des événements, Sprint 2 §8). */
public final class Events {
    public static final String EXCHANGE = "medvision.events";
    public static final String DLX = "medvision.dlx";

    public static final String EXAM_IMPORTED = "exam.imported";
    public static final String SEGMENTATION_REQUESTED = "segmentation.requested";
    public static final String SEGMENTATION_COMPLETED = "segmentation.completed";
    public static final String SEGMENTATION_FAILED = "segmentation.failed";
    public static final String REVIEW_COMPLETED = "review.completed";

    private Events() {
    }
}
