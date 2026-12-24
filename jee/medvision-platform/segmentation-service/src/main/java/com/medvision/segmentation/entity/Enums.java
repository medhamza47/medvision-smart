package com.medvision.segmentation.entity;

public final class Enums {
    private Enums() {
    }

    public enum JobStatus { PENDING, RUNNING, COMPLETED, PARTIAL, FAILED }

    public enum JobTrigger { MANUAL, AUTO }

    /** Modèles imposés par l'énoncé : U-Net (référence) et U-Net++ (avancé). */
    public enum ModelName {
        UNET("unet"), UNETPP("unetpp");
        public final String aiName;

        ModelName(String aiName) {
            this.aiName = aiName;
        }
    }
}
