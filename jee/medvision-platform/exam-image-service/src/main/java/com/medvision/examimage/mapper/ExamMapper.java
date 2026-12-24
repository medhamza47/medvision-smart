package com.medvision.examimage.mapper;

import com.medvision.examimage.dto.Dtos.ExamResponse;
import com.medvision.examimage.dto.Dtos.ExamSummary;
import com.medvision.examimage.dto.Dtos.ImageInfo;
import com.medvision.examimage.dto.Dtos.StatusChange;
import com.medvision.examimage.entity.Exam;
import com.medvision.examimage.entity.ExamImage;
import com.medvision.examimage.entity.ExamStatusHistory;
import org.mapstruct.Mapper;
import org.mapstruct.Mapping;

/** Entité -> DTO (MapStruct) : aucune entité JPA n'est exposée hors du service. */
@Mapper(componentModel = "spring")
public interface ExamMapper {
    @Mapping(target = "hasReferenceMask", expression = "java(exam.getReferenceMask() != null)")
    ExamResponse toResponse(Exam exam);

    ExamSummary toSummary(Exam exam);

    ImageInfo toInfo(ExamImage image);

    StatusChange toChange(ExamStatusHistory h);
}
