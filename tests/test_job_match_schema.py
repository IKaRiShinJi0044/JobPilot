
import pytest
from pydantic import ValidationError

from backend.schemas.job_match import (
    RequirementAssessment,
    JobMatchResult,
)


def create_assessment(requirement, weight, evidence_level="strong"):
    evidence = (
        ["使用 Python 开发 AI 求职助手"]
        if evidence_level != "none"
        else []
    )

    return RequirementAssessment(
        requirement=requirement,
        weight=weight,
        evidence_level=evidence_level,
        evidence=evidence,
        reasoning="根据简历中的相关内容进行判断"
    )


def create_result(assessments):
    return JobMatchResult(
        assessments=assessments,
        overall_score=80,
        summary="候选人与岗位具有较高匹配度"
    )


def test_total_weight_equals_one_should_pass():
    assessments = [
        create_assessment("Python开发", 0.6),
        create_assessment("项目经验", 0.4),
    ]

    result = create_result(assessments)

    assert result is not None


def test_total_weight_greater_than_one_should_fail():
    assessments = [
        create_assessment("Python开发", 0.8),
        create_assessment("项目经验", 0.7),
    ]

    with pytest.raises(ValidationError):
        create_result(assessments)


def test_total_weight_less_than_one_should_fail():
    assessments = [
        create_assessment("Python开发", 0.2),
        create_assessment("项目经验", 0.3),
    ]

    with pytest.raises(ValidationError):
        create_result(assessments)


def test_total_weight_within_tolerance_should_pass():
    assessments = [
        create_assessment("Python开发", 0.6),
        create_assessment("项目经验", 0.4005),
    ]

    result = create_result(assessments)

    assert result is not None


def test_empty_assessments_should_fail():
    with pytest.raises(ValidationError):
        create_result([])
