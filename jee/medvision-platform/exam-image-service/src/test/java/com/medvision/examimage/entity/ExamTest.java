package com.medvision.examimage.entity;

import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;

class ExamTest {
    private Exam exam() {
        return new Exam(UUID.randomUUID(), "EX-2026-000001", "P-0001", ReferenceCategory.BENIGN, null, ExamSource.UPLOAD, false, "op");
    }

    @Test
    void nominalLifecycle() {
        Exam e = exam();
        assertThat(e.getStatus()).isEqualTo(ExamStatus.IMPORTED);
        assertThat(e.changeStatus(ExamStatus.SEGMENTING, "demande", null)).isTrue();
        assertThat(e.changeStatus(ExamStatus.SEGMENTED, "fin", null)).isTrue();
        assertThat(e.changeStatus(ExamStatus.IN_REVIEW, "tâche", null)).isTrue();
        assertThat(e.changeStatus(ExamStatus.VALIDATED, "revue", null)).isTrue();
        assertThat(e.getHistory()).extracting(ExamStatusHistory::getToStatus).containsExactly(
                ExamStatus.IMPORTED, ExamStatus.SEGMENTING, ExamStatus.SEGMENTED, ExamStatus.IN_REVIEW, ExamStatus.VALIDATED);
    }

    @Test
    void forbiddenTransitionsAreIgnored() {
        Exam e = exam();
        assertThat(e.changeStatus(ExamStatus.VALIDATED, "saut", null)).isFalse();
        assertThat(e.changeStatus(ExamStatus.IMPORTED, "même statut", null)).isFalse();
        assertThat(e.getStatus()).isEqualTo(ExamStatus.IMPORTED);
    }

    @Test
    void failedSegmentationRestoresPreviousStatus() {
        Exam e = exam();
        e.changeStatus(ExamStatus.SEGMENTING, "1re", null);
        e.changeStatus(ExamStatus.SEGMENTED, "fin", null);
        e.changeStatus(ExamStatus.IN_REVIEW, "tâche", null);
        e.changeStatus(ExamStatus.VALIDATED, "ok", null);
        e.changeStatus(ExamStatus.SEGMENTING, "re-segmentation", null);
        assertThat(e.statusBeforeSegmenting()).isEqualTo(ExamStatus.VALIDATED);
        assertThat(e.changeStatus(e.statusBeforeSegmenting(), "échec", null)).isTrue();
        assertThat(e.getStatus()).isEqualTo(ExamStatus.VALIDATED);
    }
}
