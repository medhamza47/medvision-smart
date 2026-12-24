package com.medvision.review.entity;

public final class Enums {
    private Enums() {
    }

    public enum TaskStatus { TODO, IN_PROGRESS, DONE }

    public enum Priority { NORMAL, HIGH }

    public enum DecisionType { VALIDATED, CORRECTED, REJECTED }

    public enum AuditAction { CREATED, CLAIMED, RELEASED, DECIDED }

    public enum ModelName { UNET, UNETPP }
}
