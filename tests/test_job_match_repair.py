import json

from unittest.mock import patch

from backend.agent.job_match_node import job_match_node


def test_job_match_auto_repair():

    state = {
        "job_description": "熟悉 Python",
        "requirement_evidence": [
            {
                "requirement": "熟悉 Python",
                "documents": [
                    {
                        "text": "使用 Python 开发 AI 求职助手",
                        "score": 0.85
                    }
                ]
            }
        ]
    }

    # 第一次返回非法 JSON
    invalid_response = "这不是合法 JSON"

    # 第二次返回合法 JSON
    valid_response = json.dumps(
        {
            "assessments": [
                {
                    "requirement": "熟悉 Python",
                    "weight": 1.0,
                    "evidence_level": "strong",
                    "evidence": [
                        "使用 Python 开发 AI 求职助手"
                    ],
                    "reasoning": "有明确项目实践证据"
                }
            ],
            "summary": "候选人具备 Python 项目实践经验"
        },
        ensure_ascii=False
    )

    mock_response_1 = type(
        "Response",
        (),
        {
            "choices": [
                type(
                    "Choice",
                    (),
                    {
                        "message": type(
                            "Message",
                            (),
                            {"content": invalid_response}
                        )()
                    }
                )()
            ]
        }
    )()

    mock_response_2 = type(
        "Response",
        (),
        {
            "choices": [
                type(
                    "Choice",
                    (),
                    {
                        "message": type(
                            "Message",
                            (),
                            {"content": valid_response}
                        )()
                    }
                )()
            ]
        }
    )()

    with patch(
        "backend.agent.job_match_node.client.chat.completions.create",
        side_effect=[mock_response_1, mock_response_2]
    ) as mock_api:

        result = job_match_node(state)

        assert "error" not in result
        assert result["match_score"] == 100.0
        assert mock_api.call_count == 2

    print("自动修复测试通过！")


def test_job_match_repair_failure():

    state = {
        "job_description": "熟悉 Python",
        "requirement_evidence": [
            {
                "requirement": "熟悉 Python",
                "documents": [
                    {
                        "text": "使用 Python 开发 AI 求职助手",
                        "score": 0.85
                    }
                ]
            }
        ]
    }

    # 两次都模拟返回非法 JSON
    invalid_response = "这不是合法 JSON"

    def create_mock_response(content):
        return type(
            "Response",
            (),
            {
                "choices": [
                    type(
                        "Choice",
                        (),
                        {
                            "message": type(
                                "Message",
                                (),
                                {"content": content}
                            )()
                        }
                    )()
                ]
            }
        )()

    mock_response_1 = create_mock_response(invalid_response)
    mock_response_2 = create_mock_response(invalid_response)

    with patch(
        "backend.agent.job_match_node.client.chat.completions.create",
        side_effect=[mock_response_1, mock_response_2]
    ) as mock_api:

        result = job_match_node(state)

        # 必须返回错误
        assert "error" in result

        # 必须只调用两次，不能无限重试
        assert mock_api.call_count == 2

        print("错误信息：", result["error"])

    print("连续修复失败测试通过！")


if __name__ == "__main__":
    test_job_match_auto_repair()
    test_job_match_repair_failure()


def test_job_match_api_exception_during_repair():

    state = {
        "job_description": "熟悉 Python",
        "requirement_evidence": [
            {
                "requirement": "熟悉 Python",
                "documents": [
                    {
                        "text": "使用 Python 开发 AI 求职助手",
                        "score": 0.85
                    }
                ]
            }
        ]
    }

    # 第一次请求成功，但返回非法 JSON
    invalid_response = "这不是合法 JSON"

    def create_mock_response(content):
        return type(
            "Response",
            (),
            {
                "choices": [
                    type(
                        "Choice",
                        (),
                        {
                            "message": type(
                                "Message",
                                (),
                                {"content": content}
                            )()
                        }
                    )()
                ]
            }
        )()

    mock_response = create_mock_response(invalid_response)

    with patch(
        "backend.agent.job_match_node.client.chat.completions.create",
        side_effect=[
            mock_response,
            RuntimeError("模拟 LLM API 服务异常")
        ]
    ) as mock_api:

        result = job_match_node(state)

        # 必须返回错误
        assert "error" in result

        # 必须明确标记为自动修复失败
        assert "自动修复失败" in result["error"]

        # 必须包含原始 API 异常信息
        assert "模拟 LLM API 服务异常" in result["error"]

        # 只能请求两次，不能无限重试
        assert mock_api.call_count == 2

    print("自动修复 API 异常测试通过！")
