from backend.agent.graph import jobpilot_graph

def test_jobpilot_graph():
    """测试 JobPilot AI LangGraph 工作流"""

    # 模拟用户简历
    resume_text = """
    姓名：张三

    教育背景：
    人工智能专业，本科。

    专业技能：
    Python、PyTorch、机器学习、深度学习。
    了解 LangChain 和 RAG 技术。

    项目经历：
    1. 图像分类项目
    使用 PyTorch 搭建 CNN 模型，
    完成图像数据预处理、模型训练和准确率评估。

    2. AI 求职助手项目
    使用 Python、DeepSeek API、
    BGE Embedding 和 FAISS，
    实现简历分析、向量检索和岗位匹配。
    """

    # 模拟目标岗位 JD
    job_description = """
    AI 应用开发工程师

    岗位要求：
    1. 熟练使用 Python。
    2. 熟悉大语言模型 API 调用。
    3. 了解 RAG 技术和向量数据库。
    4. 有 LangChain 或 LangGraph 使用经验。
    5. 具备 FastAPI 后端开发能力。
    """

    # 初始化工作流状态
    initial_state = {
        "resume_text": resume_text,
        "job_description": job_description
    }

    print("\n===== 开始执行 JobPilot LangGraph =====")

    # 执行工作流
    result = jobpilot_graph.invoke(initial_state)
    print("\n===== 工作流错误信息 =====")
    print(result.get("error", "没有错误信息"))

    print("\n===== 简历结构化分析 =====")
    print(result.get("resume_analysis"))

    print("\n===== 简历检索结果 =====")
    print(result.get("retrieved_documents"))

    print("\n===== 岗位匹配分析 =====")
    print(result.get("job_match_analysis"))

    print("\n===== 工作流测试结束 =====")

    # 基础断言
    assert "resume_analysis" in result
    assert "retrieved_documents" in result
    assert "job_match_analysis" in result
    assert result["job_match_analysis"]

if __name__ == "__main__":
    test_jobpilot_graph()