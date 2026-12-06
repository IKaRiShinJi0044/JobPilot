from backend.services.jobpilot_service import run_job_analysis

resume_text = """
个人技能：
熟悉 Python，掌握 FastAPI、PyTorch 和 LangChain。

项目经历：
使用 Python 和 LangChain 开发大语言模型智能问答系统，实现文档检索和问答。

使用 FastAPI 开发后端接口，实现用户注册、登录和数据库数据管理。

使用 PyTorch 构建图像分类模型，完成数据预处理、模型训练和准确率评估。

其他技能：
熟悉 Git，能够进行代码版本管理和团队协作。
"""

job_description = """
AI 应用开发工程师

岗位职责：
1. 使用 Python 开发 AI 应用。
2. 参与基于大语言模型的应用开发。
3. 开发和维护后端 API 服务。
4. 参与 RAG 检索增强生成系统开发。

岗位要求：
1. 熟悉 Python。
2. 了解 FastAPI 等后端开发框架。
3. 具备 LangChain 或其他 LLM 应用开发经验。
4. 具备良好的代码规范和问题解决能力。
"""

def main():
    result = run_job_analysis(
        resume_text=resume_text,
        job_description=job_description,
        top_k=3
    )

    print("\n===== JobPilot AI 端到端测试 =====")

    print("\n===== 结构化简历分析 =====")
    print(result["resume_analysis"])

    print("\n===== JD 相关简历证据 =====")

    for item in result["retrieved_documents"]:
        print(f"相似度：{item['score']:.4f}")
        print(f"内容：{item['text']}\n")

    print("\n===== 岗位匹配分析 =====")
    print(result["job_match_analysis"])

if __name__ == "__main__":
    main()