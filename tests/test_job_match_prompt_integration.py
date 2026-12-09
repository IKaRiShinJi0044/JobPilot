
import json
from unittest.mock import MagicMock, patch

from backend.agent.job_match_node import job_match_node
from backend.prompts.prompt_manager import get_prompt


def test_job_match_node_uses_prompt_manager():
    """验证岗位匹配节点使用 Prompt 管理器，并正确调用 LLM。"""

    mock_result = {
        "summary": "候选人与岗位要求具有较高匹配度。",
        "overall_score": 100,
        "assessments": [
            {
                "requirement": "Python开发",
                "evidence_level": "strong",
                "weight": 1.0,
                "evidence": ["候选人熟悉Python开发"],
                "reasoning": "简历中存在对应的明确证据。"
            }
        ]
    }

    mock_response = MagicMock()
    mock_response.choices[0].message.content = json.dumps(
        mock_result,
        ensure_ascii=False
    )

    state = {
        "resume_text": "候选人熟悉Python开发，具有相关项目经验。",
        "job_description": "岗位要求：Python开发",
        "requirement_evidence": [
            {
                "requirement": "Python开发",
                "documents": [
                    {
                        "text": "候选人熟悉Python开发",
                        "score": 0.9
                    }
                ]
            }
        ]
    }

    with patch(
        "backend.agent.job_match_node.client.chat.completions.create",
        return_value=mock_response
    ) as mock_llm:

        result = job_match_node(state)

    # 1. 验证节点执行成功
    assert "error" not in result, f"岗位匹配执行失败：{result}"

    # 2. 验证 LLM 只调用一次，没有触发自动修复
    mock_llm.assert_called_once()

    # 3. 获取实际发送给 LLM 的消息
    messages = mock_llm.call_args.kwargs["messages"]

    system_prompt = messages[0]["content"]
    user_prompt = messages[1]["content"]

    # 4. 验证 System Prompt 来自 Prompt 管理器
    assert system_prompt == get_prompt("job_match")

    # 5. 验证 User Prompt 包含岗位要求和检索证据
    assert "Python开发" in user_prompt
    assert "候选人熟悉Python开发" in user_prompt

    # 6. 验证返回结果
    assert result["match_score"] == 100
    assert result["job_match_result"]["summary"] == mock_result["summary"]
    assert result["job_match_result"]["assessments"][0]["evidence_level"] == "strong"
