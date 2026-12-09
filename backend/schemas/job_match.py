
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)


class RequirementAssessment(BaseModel):
    """单项岗位要求的匹配分析"""

    requirement: str = Field(
        min_length=1,
        description="岗位要求"
    )

    # 权重必须由模型明确提供，不能静默使用默认值
    weight: float = Field(
        gt=0,
        le=1,
        description="岗位要求相对权重"
    )

    evidence_level: Literal[
        "strong",
        "partial",
        "declared",
        "none"
    ] = Field(
        description="证据等级"
    )

    evidence: list[str] = Field(
        default_factory=list,
        description="支持判断的简历证据"
    )

    reasoning: str = Field(
        min_length=1,
        description="匹配判断理由"
    )

    @field_validator("requirement", "reasoning")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("文本内容不能为空")

        return value

    @field_validator("evidence")
    @classmethod
    def validate_evidence(cls, value: list[str]) -> list[str]:
        cleaned = []

        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("证据内容不能是空字符串")

            cleaned.append(item.strip())

        return cleaned

    @model_validator(mode="after")
    def validate_evidence_level(self):
        # 没有证据时，不允许携带证据内容
        if self.evidence_level == "none" and self.evidence:
            raise ValueError(
                "证据等级为 none 时，evidence 必须为空"
            )

        # strong、partial 和 declared 必须有实际证据
        if self.evidence_level in ("strong", "partial", "declared"):
            if not self.evidence:
                raise ValueError(
                    f"{self.evidence_level} 等级必须提供证据"
                )

        return self


class JobMatchResult(BaseModel):
    """完整岗位匹配评分结果"""

    assessments: list[RequirementAssessment] = Field(
        min_length=1,
        description="每项岗位要求的评估结果"
    )

    overall_score: float = Field(
        ge=0,
        le=100,
        description="最终岗位匹配度"
    )

    summary: str = Field(
        min_length=1,
        description="整体匹配情况总结"
    )

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("匹配总结不能为空")

        return value

    @model_validator(mode="after")
    def validate_total_weight(self):
        """确保所有岗位要求的权重总和接近 1.0"""

        total_weight = sum(
            item.weight for item in self.assessments
        )

        if abs(total_weight - 1.0) > 0.001:
            raise ValueError(
                f"岗位权重总和必须接近 1.0，当前为 {total_weight:.4f}"
            )

        return self


def calculate_match_score(
    assessments: list[RequirementAssessment]
) -> float:
    """根据证据等级和相对权重计算加权匹配度"""

    if not assessments:
        raise ValueError("岗位评估列表不能为空")

    score_mapping = {
        "strong": 100,
        "partial": 70,
        "declared": 30,
        "none": 0
    }

    total_weight = sum(
        item.weight for item in assessments
    )

    if total_weight <= 0:
        raise ValueError("岗位权重总和必须大于 0")

    weighted_score = sum(
        score_mapping[item.evidence_level] * item.weight
        for item in assessments
    )

    return round(weighted_score / total_weight, 2)
