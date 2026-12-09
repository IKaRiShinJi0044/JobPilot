
import pytest
from unittest.mock import patch

from backend.prompts import prompt_manager
from backend.prompts.prompt_manager import (
    PROMPT_REGISTRY,
    PROMPT_METADATA,
    get_prompt,
    get_prompt_metadata,
    render_prompt,
    validate_prompts,
)


EXPECTED_PROMPTS = [
    "resume_analysis",
    "rag_analysis",
    "job_match",
    "job_match_user",
    "job_match_repair",
]


@pytest.mark.parametrize("name", EXPECTED_PROMPTS)
def test_get_prompt_success(name):
    prompt = get_prompt(name)

    assert isinstance(prompt, str)
    assert prompt.strip()


def test_all_prompts_registered():
    for name in EXPECTED_PROMPTS:
        assert name in PROMPT_REGISTRY
        assert name in PROMPT_METADATA


@pytest.mark.parametrize(
    "name",
    ["job_match_user", "job_match_repair"]
)
def test_new_prompt_metadata(name):
    metadata = get_prompt_metadata(name)

    assert metadata["version"] == "1.0.0"
    assert len(metadata["sha256"]) == 64


def test_unknown_prompt_name():
    with pytest.raises(ValueError, match="没有找到 Prompt"):
        get_prompt("not_exists")


@pytest.mark.parametrize("name", ["", "   ", "\t"])
def test_empty_prompt_name(name):
    with pytest.raises(ValueError, match="Prompt 名称不能为空"):
        get_prompt(name)


def test_validate_prompts():
    validate_prompts()


def test_prompt_registry_is_read_only():
    with pytest.raises(TypeError):
        PROMPT_REGISTRY["test_prompt"] = "test"


def test_prompt_tampering_detection():
    modified_registry = dict(prompt_manager.PROMPT_REGISTRY)

    modified_registry["resume_analysis"] += "\n未经授权的修改"

    with patch.object(
        prompt_manager,
        "PROMPT_REGISTRY",
        modified_registry
    ):
        with pytest.raises(ValueError, match="完整性校验失败"):
            prompt_manager.get_prompt("resume_analysis")


def test_validate_detects_tampering():
    modified_registry = dict(prompt_manager.PROMPT_REGISTRY)

    modified_registry["job_match"] += "\n测试修改"

    with patch.object(
        prompt_manager,
        "PROMPT_REGISTRY",
        modified_registry
    ):
        with pytest.raises(ValueError, match="完整性校验失败"):
            prompt_manager.validate_prompts()


def test_render_job_match_user_prompt():
    result = render_prompt(
        "job_match_user",
        job_description="Python 后端工程师",
        context="使用 Python 开发后端服务"
    )

    assert "__JOB_DESCRIPTION__" not in result
    assert "__CONTEXT__" not in result

    assert "Python 后端工程师" in result
    assert "使用 Python 开发后端服务" in result


def test_render_job_match_repair_prompt():
    result = render_prompt(
        "job_match_repair",
        first_error="JSON 格式错误",
        original_result='{"assessments": []}',
        expected_requirements="Python、FastAPI",
        context="使用 Python 开发后端服务"
    )

    assert "__FIRST_ERROR__" not in result
    assert "__ORIGINAL_RESULT__" not in result
    assert "__EXPECTED_REQUIREMENTS__" not in result
    assert "__CONTEXT__" not in result

    assert "JSON 格式错误" in result
    assert "Python、FastAPI" in result


def test_render_prompt_unknown_placeholder():
    with pytest.raises(ValueError, match="不存在占位符"):
        render_prompt(
            "job_match_user",
            unknown_variable="test"
        )


def test_render_prompt_non_string_variable():
    with pytest.raises(TypeError, match="必须是字符串"):
        render_prompt(
            "job_match_user",
            context=123
        )
