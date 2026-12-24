package com.medvision.review.entity;

import com.medvision.common.web.ApiException;
import com.medvision.review.entity.Enums.DecisionType;
import com.medvision.review.entity.Enums.Priority;
import com.medvision.review.entity.Enums.TaskStatus;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;

import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class ReviewTaskTest {
    @Test
    void priorityFollowsInterModelDisagreement() {
        assertThat(new ReviewTask(UUID.randomUUID(), UUID.randomUUID(), 0.5, 0.7).getPriority()).isEqualTo(Priority.HIGH);
        assertThat(new ReviewTask(UUID.randomUUID(), UUID.randomUUID(), 0.9, 0.7).getPriority()).isEqualTo(Priority.NORMAL);
        assertThat(new ReviewTask(UUID.randomUUID(), UUID.randomUUID(), null, 0.7).getPriority()).isEqualTo(Priority.NORMAL);
    }

    @Test
    void claimIsExclusiveAndDecisionReservedToAssignee() {
        ReviewTask t = new ReviewTask(UUID.randomUUID(), UUID.randomUUID(), 0.8, 0.7);
        t.claim("radiologue1");
        assertThatThrownBy(() -> t.claim("radiologue2")).extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.CONFLICT);
        var d = new ReviewDecision(t, DecisionType.VALIDATED, Enums.ModelName.UNETPP, UUID.randomUUID(), null, null, "radiologue2");
        assertThatThrownBy(() -> t.decide(d, "radiologue2")).extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.FORBIDDEN);
        t.decide(new ReviewDecision(t, DecisionType.VALIDATED, Enums.ModelName.UNETPP, UUID.randomUUID(), null, null, "radiologue1"), "radiologue1");
        assertThat(t.getStatus()).isEqualTo(TaskStatus.DONE);
        assertThat(t.getAudit()).extracting(ReviewAuditEntry::getAction)
                .containsExactly(Enums.AuditAction.CREATED, Enums.AuditAction.CLAIMED, Enums.AuditAction.DECIDED);
    }

    @Test
    void decisionRequiresClaim() {
        ReviewTask t = new ReviewTask(UUID.randomUUID(), UUID.randomUUID(), 0.8, 0.7);
        var d = new ReviewDecision(t, DecisionType.REJECTED, null, null, null, "flou", "r");
        assertThatThrownBy(() -> t.decide(d, "r")).extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.CONFLICT);
    }
}
