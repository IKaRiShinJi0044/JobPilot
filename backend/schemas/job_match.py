from typing import Literal
from pydantic import BaseModel, Field

class RequirementAssessment(BaseModel):
    """单项岗位要求的匹配分析"""

    requirement: str = Field(
        description="岗位要求"
    )

    # 岗位要求权重，范围为 0 到 1
    weight: float = Field(
        default=1.0,
        gt=0,
        le=1,
        description="岗位要求权重"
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
        description="匹配判断理由"
    )

class JobMatchResult(BaseModel):
    """完整岗位匹配评分结果"""

    assessments: list[RequirementAssessment] = Field(
        description="每项岗位要求的评估结果"
    )

    overall_score: float = Field(
        ge=0,
        le=100,
        description="最终岗位匹配度"
    )

    summary: str = Field(
        description="整体匹配情况总结"
    )

def calculate_match_score(
    assessments: list[RequirementAssessment]
) -> float:
    """根据证据等级和岗位权重计算加权匹配度"""

    if not assessments:
        return 0.0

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
        return 0.0

    weighted_score = sum(
        score_mapping[item.evidence_level] * item.weight
        for item in assessments
    )

    return round(weighted_score / total_weight, 2)