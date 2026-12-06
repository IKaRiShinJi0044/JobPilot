from backend.agent.graph import run_jobpilot_agent

def test_empty_resume():
    """测试空简历输入"""

    result = run_jobpilot_agent(
        resume_text="",
        job_description="AI 应用开发工程师"
    )

    print("\n===== 空简历测试 =====")
    print(result)

    assert result["success"] is False
    assert result["error"] == "简历内容不能为空"

def test_empty_jd():
    """测试空 JD 输入"""

    result = run_jobpilot_agent(
        resume_text="Python、PyTorch、DeepSeek API",
        job_description=""
    )

    print("\n===== 空 JD 测试 =====")
    print(result)

    assert result["success"] is False
    assert result["error"] == "岗位 JD 不能为空"


def test_success():
    """测试正常执行"""

    resume_text = """
    专业技能：Python、PyTorch、DeepSeek API、
    BGE Embedding、FAISS、RAG。

    项目经历：
    使用 Python 和 DeepSeek API 开发 AI 求职助手，
    使用 BGE 和 FAISS 实现简历向量检索。
    """

    job_description = """
    AI 应用开发工程师：
    1. 熟悉 Python。
    2. 熟悉大模型 API。
    3. 了解 RAG 和向量数据库。
    """

    result = run_jobpilot_agent(
        resume_text=resume_text,
        job_description=job_description
    )

    print("\n===== 正常执行测试 =====")
    print("success:", result["success"])
    print("error:", result["error"])

    if result["success"]:
        print("简历分析：", result["data"]["resume_analysis"])
        print("岗位匹配：", result["data"]["job_match_analysis"])
        print("岗位匹配度：", result["data"]["match_score"])
        print("结构化评分：", result["data"]["job_match_result"])

    assert result["success"] is True
    assert result["data"]["resume_analysis"]
    assert result["data"]["retrieved_documents"]
    assert result["data"]["job_match_analysis"]

if __name__ == "__main__":
    test_empty_resume()
    test_empty_jd()
    test_success()

    print("\n所有 Agent 测试通过！")