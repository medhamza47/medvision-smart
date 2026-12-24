package com.medvision.segmentation.web;

import com.medvision.segmentation.dto.Dtos.PredictionResponse;
import com.medvision.segmentation.dto.Dtos.ResultDto;
import com.medvision.segmentation.entity.SegmentationJob;
import com.medvision.segmentation.entity.SegmentationResult;
import org.springframework.stereotype.Component;

import java.util.Comparator;

@Component
public class PredictionMapper {
    public PredictionResponse toResponse(SegmentationJob j) {
        return new PredictionResponse(j.getId(), j.getExamId(), j.getStatus(), j.getInterModelDice(),
                j.getResults().stream().sorted(Comparator.comparing(SegmentationResult::getModelName)).map(this::toDto).toList(),
                j.getRequestedBy(), j.getErrorCode(), j.getErrorMessage(), j.getCreatedAt(), j.getCompletedAt());
    }

    public ResultDto toDto(SegmentationResult r) {
        return new ResultDto(r.getId(), r.getModelName(), r.getModelVersion(), r.getThreshold(), r.getLatencyMs(),
                r.getLesionRatio(), r.getMeanConfidence(), r.getComponentCount(), r.getDiceVsReference(), r.getIouVsReference());
    }
}
