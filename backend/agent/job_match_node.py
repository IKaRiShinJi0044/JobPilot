import json
import re

from backend.schemas.job_match import (
    RequirementAssessment,
    JobMatchResult,
    calculate_match_score,
)

from backend.agent.state import JobPilotState
from backend.services.llm_service import client
from backend.prompts.prompt_manager import get_prompt, render_prompt


def normalize_evidence_text(text: str) -> str:
    """
    统一空白字符，便于验证证据是否来自原始简历文本。
    不删除标点，不改变实际文字内容。
    """
    return re.sub(r"\s+", "", text).casefold()


def validate_evidence_source(
    assessments: list[RequirementAssessment],
    requirement_evidence: list[dict],
) -> None:
    """
    验证模型提供的证据是否真实存在于对应岗位要求的检索文档中。
    """

    evidence_map = {}

    for item in requirement_evidence:
        requirement = item["requirement"]
        documents = item.get("documents", [])

        source_texts = []

        for document in documents:
            text = document.get("text", "")

            if isinstance(text, str) and text.strip():
                source_texts.append(
                    normalize_evidence_text(text)
                )

        evidence_map[requirement] = source_texts

    for assessment in assessments:
        requirement = assessment.requirement
        source_texts = evidence_map.get(requirement, [])

        for evidence in assessment.evidence:
            normalized_evidence = normalize_evidence_text(
                evidence
            )

            if not normalized_evidence:
                raise ValueError(
                    f"岗位要求「{requirement}」存在空证据"
                )

            if not any(
                normalized_evidence in source_text
                for source_text in source_texts
            ):
                raise ValueError(
                    f"岗位要求「{requirement}」的证据"
                    f"无法在对应简历检索结果中找到：{evidence}"
                )


def job_match_node(state: JobPilotState) -> dict:
    """
    岗位匹配节点：
    1. 获取岗位要求及对应简历证据
    2. 调用 LLM 进行逐项分析
    3. 校验结构化输出
    4. 校验证据真实性
    5. 自动计算岗位匹配分数
    6. 必要时进行一次 JSON 自动修复
    """

    job_description = state.get("job_description", "")
    requirement_evidence = state.get("requirement_evidence", [])

    if not isinstance(job_description, str) or not job_description.strip():
        return {"error": "岗位 JD 不能为空"}

    if not isinstance(requirement_evidence, list) or not requirement_evidence:
        return {"error": "缺少岗位要求对应的检索证据"}

    try:
        # 第一步：检查检索数据结构

        expected_requirements = []

        for item in requirement_evidence:

            if not isinstance(item, dict):
                raise ValueError("岗位检索数据格式错误")

            requirement = item.get("requirement")
            documents = item.get("documents", [])

            if not isinstance(requirement, str) or not requirement.strip():
                raise ValueError("存在无效的岗位要求")

            if not isinstance(documents, list):
                raise ValueError(
                    f"岗位要求「{requirement}」的检索结果格式错误"
                )

            for document in documents:
                if not isinstance(document, dict):
                    raise ValueError(
                        f"岗位要求「{requirement}」存在无效的检索文档"
                    )

                text = document.get("text")

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"岗位要求「{requirement}」存在无效的证据文本"
                    )

                score = document.get("score", 0)

                if (
                        isinstance(score, bool)
                        or not isinstance(score, (int, float))
                        or not 0 <= score <= 1
                ):
                    raise ValueError(
                        f"岗位要求「{requirement}」存在无效的相似度分数"
                    )

            expected_requirements.append(requirement)

        if len(expected_requirements) != len(set(expected_requirements)):
            raise ValueError("检索结果中存在重复的岗位要求")

        # 第二步：组织检索证据

        evidence_context = []

        for index, item in enumerate(requirement_evidence, start=1):

            requirement = item["requirement"]
            documents = item["documents"]

            evidence_context.append(
                f"\n岗位要求 {index}：{requirement}"
            )

            if not documents:
                evidence_context.append(
                    "没有检索到相关简历证据"
                )
                continue

            for doc_index, document in enumerate(documents, start=1):

                text = document.get("text", "")
                score = document.get("score", 0)

                evidence_context.append(
                    f"证据 {doc_index}：{text}"
                    f"（相似度：{score:.4f}）"
                )

        context = "\n".join(evidence_context)

        # 第三步：从 Prompt 管理器获取并渲染 User Prompt

        user_prompt = render_prompt(
            "job_match_user",
            job_description=job_description,
            context=context,
        )

        # 第四步：调用 LLM

        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {
                    "role": "system",
                    "content": get_prompt("job_match"),
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            stream=False,
            extra_body={
                "thinking": {
                    "type": "disabled"
                }
            },
        )

        result = response.choices[0].message.content

        if not result:
            return {
                "error": "AI 没有返回有效的岗位匹配分析"
            }

        # 第五步：统一解析和校验函数

        def parse_and_validate(raw_result: str) -> JobMatchResult:

            cleaned_result = raw_result.strip()

            cleaned_result = re.sub(
                r"^```(?:json)?\s*",
                "",
                cleaned_result,
                flags=re.IGNORECASE,
            )

            cleaned_result = re.sub(
                r"\s*```$",
                "",
                cleaned_result,
            )

            result_data = json.loads(cleaned_result)

            if not isinstance(result_data, dict):
                raise ValueError("返回结果必须是 JSON 对象")

            raw_assessments = result_data.get("assessments")

            if not isinstance(raw_assessments, list):
                raise ValueError("assessments 必须是列表")

            assessments = [
                RequirementAssessment.model_validate(item)
                for item in raw_assessments
            ]

            actual_requirements = [
                item.requirement
                for item in assessments
            ]

            # 检查岗位要求是否完整且唯一

            if (
                set(expected_requirements) != set(actual_requirements)
                or len(actual_requirements) != len(set(actual_requirements))
                or len(actual_requirements) != len(expected_requirements)
            ):
                raise ValueError(
                    "AI 返回的评估项目与岗位要求不一致或存在重复"
                )

            # 检查权重

            total_weight = sum(
                item.weight for item in assessments
            )

            if abs(total_weight - 1.0) > 0.001:
                raise ValueError(
                    f"岗位权重总和不合法：{total_weight}，要求总和为 1"
                )

            # 验证证据真实性

            validate_evidence_source(
                assessments,
                requirement_evidence,
            )

            # 由 Python 计算分数，不采用模型自行计算的分数

            overall_score = calculate_match_score(assessments)

            return JobMatchResult(
                assessments=assessments,
                overall_score=overall_score,
                summary=result_data.get("summary", ""),
            )

        # 第六步：第一次解析

        try:

            match_result = parse_and_validate(result)

        except (ValueError, KeyError, TypeError) as first_error:

            print(
                f"第一次解析失败，准备自动修复：{first_error}"
            )

            # 第七步：从 Prompt 管理器获取并渲染 Repair Prompt

            repair_prompt = render_prompt(
                "job_match_repair",
                first_error=str(first_error),
                original_result=result,
                expected_requirements=json.dumps(
                    expected_requirements,
                    ensure_ascii=False,
                ),
                context=context,
            )

            try:

                repair_response = client.chat.completions.create(
                    model="deepseek-flash",
                    messages=[
                        {
                            "role": "system",
                            "content": get_prompt("job_match"),
                        },
                        {
                            "role": "user",
                            "content": repair_prompt,
                        },
                    ],
                    stream=False,
                    extra_body={
                        "thinking": {
                            "type": "disabled"
                        }
                    },
                )

                repaired_result = (
                    repair_response.choices[0].message.content
                )

                if not repaired_result:
                    return {
                        "error": "AI 自动修复失败：没有返回有效内容"
                    }

                # 修复结果必须重新通过全部校验

                match_result = parse_and_validate(
                    repaired_result
                )

                print("AI 输出自动修复成功！")


            except Exception as repair_error:

                return {

                    "error": (

                        f"岗位匹配结果自动修复失败："

                        f"{type(repair_error).__name__}: {str(repair_error)}"

                    )

                }

        # 第八步：返回结果

        return {
            "job_match_analysis": match_result.summary,
            "job_match_result": match_result.model_dump(mode="json"),
            "match_score": match_result.overall_score,
        }

    except Exception as e:

        return {
            "error": f"岗位匹配分析失败：{str(e)}"
        }