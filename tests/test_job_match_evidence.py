import pytest

from backend.agent.job_match_node import validate_evidence_source
from backend.schemas.job_match import RequirementAssessment


def create_assessment(requirement, evidence):
    return RequirementAssessment(
        requirement=requirement,
        weight=1.0,
        evidence_level="strong",
        evidence=evidence,
        reasoning="有明确的简历证据支持"
    )

def test_valid_evidence_should_pass():
    """真实证据应该通过校验"""

    assessments = [
        create_assessment(
            "熟悉 Python 开发",
            ["使用 Python 开发后端服务"]
        )
    ]

    requirement_evidence = [
        {
            "requirement": "熟悉 Python 开发",
            "documents": [
                {
                    "text": "项目中使用 Python 开发后端服务",
                    "score": 0.85
                }
            ]
        }
    ]

    validate_evidence_source(
        assessments,
        requirement_evidence
    )

def test_fabricated_evidence_should_fail():
    """模型编造的证据应该被拒绝"""

    assessments = [
        create_assessment(
            "熟悉 Python 开发",
            ["独立开发了百万级用户系统"]
        )
    ]

    requirement_evidence = [
        {
            "requirement": "熟悉 Python 开发",
            "documents": [
                {
                    "text": "学习过 Python 基础语法",
                    "score": 0.85
                }
            ]
        }
    ]

    with pytest.raises(ValueError, match="无法在对应简历检索结果中找到"):
        validate_evidence_source(
            assessments,
            requirement_evidence
        )

def test_cross_requirement_evidence_should_fail():
    """其他岗位要求下的证据不能被引用"""

    assessments = [
        create_assessment(
            "熟悉 Python 开发",
            ["使用 Docker 部署项目"]
        )
    ]

    requirement_evidence = [
        {
            "requirement": "熟悉 Python 开发",
            "documents": [
                {
                    "text": "使用 Python 编写数据处理脚本",
                    "score": 0.85
                }
            ]
        },
        {
            "requirement": "熟悉 Docker",
            "documents": [
                {
                    "text": "使用 Docker 部署项目",
                    "score": 0.90
                }
            ]
        }
    ]

    with pytest.raises(ValueError, match="无法在对应简历检索结果中找到"):
        validate_evidence_source(
            assessments,
            requirement_evidence
        )