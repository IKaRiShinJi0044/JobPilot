
from backend.schemas.job_match import (
    RequirementAssessment,
    JobMatchResult,
    calculate_match_score
)

import json
import re

from backend.agent.state import JobPilotState
from backend.services.llm_service import client
from backend.prompts.prompt_manager import get_prompt


def job_match_node(state: JobPilotState) -> dict:
    """
    岗位匹配节点：
    根据每项岗位要求及其对应的简历证据，
    生成可解释的岗位匹配分析。
    """

    job_description = state.get("job_description", "")
    requirement_evidence = state.get("requirement_evidence", [])

    if not job_description.strip():
        return {"error": "岗位 JD 不能为空"}

    if not requirement_evidence:
        return {"error": "缺少岗位要求对应的检索证据"}

    try:
        # 按岗位要求组织简历证据
        evidence_context = []

        for index, item in enumerate(requirement_evidence, start=1):
            requirement = item["requirement"]
            documents = item["documents"]

            evidence_context.append(
                f"\n岗位要求 {index}：{requirement}"
            )

            if not documents:
                evidence_context.append("没有检索到相关简历证据")
                continue

            for doc_index, document in enumerate(documents, start=1):
                evidence_context.append(
                    f"证据 {doc_index}：{document['text']}"
                    f"（相似度：{document['score']:.4f}）"
                )

        context = "\n".join(evidence_context)

        user_prompt = f"""
请根据候选人的简历证据，分析其与目标岗位的匹配情况。

【目标岗位 JD】
{job_description}

【按岗位要求组织的简历证据】
{context}

请严格遵守以下规则：

1. 必须逐项分析岗位要求。
2. 每项要求只能使用其对应的简历证据进行判断。
3. 不得把其他岗位要求下的证据直接当作当前要求的证据。
4. 没有证据支持的能力，必须标记为 none。
5. 只有技能列表声明，没有项目实践证据，标记为 declared。
6. 有部分实际实践证据，但不足以完全满足要求，标记为 partial。
7. 有明确项目实践证据，能够支撑岗位要求，标记为 strong。
8. 不得编造候选人的技能、经历和项目成果。
9. 相似度分数只用于检索排序，不能直接作为能力评分。
10. 必须覆盖所有岗位要求。
11. 必须根据岗位要求的重要程度分配 weight。
12. weight 必须是 0 到 1 之间的大于 0 的数字。
13. 所有岗位要求的 weight 总和必须等于 1。
14. 核心技术能力和明确的任职必要条件应获得较高权重。
15. 次要技能和加分项应获得较低权重。
16. 不得因为候选人具备某项技能，就提高该项岗位要求的权重。
17. 权重必须根据 JD 本身的重要程度确定，而不是根据候选人的匹配情况确定。

请严格按照以下 JSON 格式返回，不要输出 Markdown 代码块：

{{
    "assessments": [
        {{
            "requirement": "岗位要求原文",
            "weight": 0.5,
            "evidence_level": "strong",
            "evidence": ["对应的简历证据"],
            "reasoning": "判断理由"
        }}
    ],
    "summary": "整体匹配情况总结"
}}

注意：
evidence_level 只能是 strong、partial、declared、none 四种值。
assessments 中每项岗位要求必须有且只有一个对应评估。
"""

        response = client.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {
                    "role": "system",
                    "content": get_prompt("job_match")
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            stream=False,
            extra_body={
                "thinking": {
                    "type": "disabled"
                }
            }
        )

        result = response.choices[0].message.content

        if not result:
            return {"error": "AI 没有返回有效的岗位匹配分析"}

        # 统一解析和校验函数
        def parse_and_validate(raw_result: str) -> JobMatchResult:

            cleaned_result = raw_result.strip()

            cleaned_result = re.sub(
                r"^```(?:json)?\s*",
                "",
                cleaned_result,
                flags=re.IGNORECASE
            )

            cleaned_result = re.sub(
                r"\s*```$",
                "",
                cleaned_result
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

            expected_requirements = [
                item["requirement"]
                for item in requirement_evidence
            ]

            actual_requirements = [
                item.requirement
                for item in assessments
            ]

            if (
                set(expected_requirements) != set(actual_requirements)
                or len(actual_requirements) != len(set(actual_requirements))
            ):
                raise ValueError(
                    "AI 返回的评估项目与岗位要求不一致或存在重复"
                )

            total_weight = sum(
                item.weight for item in assessments
            )

            if abs(total_weight - 1.0) > 0.001:
                raise ValueError(
                    f"岗位权重总和不合法：{total_weight}，要求总和为 1"
                )

            overall_score = calculate_match_score(assessments)

            return JobMatchResult(
                assessments=assessments,
                overall_score=overall_score,
                summary=result_data.get("summary", "")
            )

        # 第一次解析
        try:
            match_result = parse_and_validate(result)

        except (ValueError, KeyError, TypeError) as first_error:

            print(f"第一次解析失败，准备自动修复：{first_error}")

            repair_prompt = f"""
你是一个 JSON 数据修复助手。

上一次模型返回的数据未通过 Python 校验。

【校验错误】
{str(first_error)}

【原始模型输出】
{result}

【必须满足的要求】
1. 只返回合法 JSON，不要使用 Markdown 代码块。
2. 顶层必须包含 assessments 和 summary。
3. assessments 必须覆盖以下所有岗位要求，每项只能出现一次：
{json.dumps(
    [item["requirement"] for item in requirement_evidence],
    ensure_ascii=False
)}
4. 每项必须包含 requirement、weight、evidence_level、evidence、reasoning。
5. weight 必须大于 0 且不超过 1。
6. 所有 weight 总和必须等于 1。
7. evidence_level 只能是 strong、partial、declared、none。
8. 不得编造简历中不存在的证据。
9. 尽可能保留原始分析结论，只修复不符合要求的部分。

请直接输出修复后的完整 JSON。
"""

            try:
                repair_response = client.chat.completions.create(
                    model="deepseek-flash",
                    messages=[
                        {
                            "role": "system",
                            "content": get_prompt("job_match")
                        },
                        {
                            "role": "user",
                            "content": repair_prompt
                        }
                    ],
                    stream=False,
                    extra_body={
                        "thinking": {
                            "type": "disabled"
                        }
                    }
                )

                repaired_result = (
                    repair_response.choices[0].message.content
                )

                if not repaired_result:
                    return {
                        "error": "AI 自动修复失败：没有返回有效内容"
                    }

                match_result = parse_and_validate(repaired_result)

                print("AI 输出自动修复成功！")

            except (ValueError, KeyError, TypeError) as repair_error:
                return {
                    "error": (
                        f"岗位匹配结果自动修复失败：{str(repair_error)}"
                    )
                }

        return {
            "job_match_analysis": match_result.summary,
            "job_match_result": match_result.model_dump(mode="json"),
            "match_score": match_result.overall_score
        }

    except Exception as e:
        return {
            "error": f"岗位匹配分析失败：{str(e)}"
        }
