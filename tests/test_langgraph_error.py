from unittest.mock import patch

from backend.agent.graph import jobpilot_graph


def test_resume_analysis_error():
    """测试简历分析失败后，工作流是否停止"""

    initial_state = {
        "resume_text": "这是一份测试简历",
        "job_description": "AI 应用开发工程师"
    }

    # 模拟简历分析节点发生异常
    with patch(
        "backend.agent.resume_node.analyze_resume",
        side_effect=Exception("模拟 DeepSeek API 调用失败")
    ):
        result = jobpilot_graph.invoke(initial_state)

    print("\n===== LangGraph 故障测试 =====")
    print("错误信息：", result.get("error"))
    print("简历分析结果：", result.get("resume_analysis"))
    print("检索结果：", result.get("retrieved_documents"))
    print("岗位匹配结果：", result.get("job_match_analysis"))

    # 验证错误被捕获
    assert "简历分析失败" in result.get("error", "")

    # 验证后续节点没有执行
    assert "retrieved_documents" not in result
    assert "job_match_analysis" not in result

    print("\n故障测试通过！")

if __name__ == "__main__":
    test_resume_analysis_error()