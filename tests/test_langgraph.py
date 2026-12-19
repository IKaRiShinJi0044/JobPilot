
from unittest.mock import Mock

from backend.agent.graph import jobpilot_graph


def test_jobpilot_graph(monkeypatch):
    """测试 LangGraph 正常工作流，不请求外部 LLM API。"""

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

    job_description = """
    AI 应用开发工程师

    岗位要求：
    1. 熟练使用 Python。
    2. 熟悉大语言模型 API 调用。
    3. 了解 RAG 技术和向量数据库。
    4. 有 LangChain 或 LangGraph 使用经验。
    5. 具备 FastAPI 后端开发能力。
    """

    # 1. Mock 简历分析
    mock_resume_analysis = Mock()
    mock_resume_analysis.model_dump.return_value = {
        "candidate_name": "张三",
        "skills": [
            {
                "name": "Python",
                "status": "evidenced",
                "evidence": "AI 求职助手项目使用 Python。",
            },
            {
                "name": "PyTorch",
                "status": "evidenced",
                "evidence": "图像分类项目使用 PyTorch。",
            },
        ],
        "recommended_positions": [],
        "missing_information": [],
        "overall_summary": "具备 Python 和机器学习项目经验。",
    }

    monkeypatch.setattr(
        "backend.agent.resume_node.analyze_resume",
        Mock(return_value=mock_resume_analysis),
    )

    # 2. Mock 向量检索，保留真实 retrieval_node
    class MockVectorStore:
        DOCUMENTS = {
            "AI 应用开发工程师": [],
            "熟练使用 Python": [
                "Python、PyTorch、机器学习、深度学习。"
            ],
            "熟悉大语言模型 API 调用": [
                "使用 Python、DeepSeek API、"
            ],
            "了解 RAG 技术和向量数据库": [
                "BGE Embedding 和 FAISS，"
            ],
            "有 LangChain 或 LangGraph 使用经验": [
                "了解 LangChain 和 RAG 技术。"
            ],
            "具备 FastAPI 后端开发能力": [],
        }

        def add_texts(self, texts):
            self.texts = texts

        def search(self, query, top_k=3):
            documents = self.DOCUMENTS.get(query, [])

            return [
                {
                    "text": text,
                    "score": 0.85,
                    "index": index,
                }
                for index, text in enumerate(documents[:top_k])
            ]

    monkeypatch.setattr(
        "backend.agent.retrieval_node.VectorStore",
        MockVectorStore,
    )

    # 3. Mock 岗位匹配 LLM
    mock_llm_response = Mock()
    mock_llm_response.choices = [
        Mock(
            message=Mock(
                content="""{
                    "assessments": [
                        {
                            "requirement": "AI 应用开发工程师",
                            "weight": 0.1,
                            "evidence_level": "none",
                            "evidence": [],
                            "reasoning": "这是岗位名称，不是具体技能要求。"
                        },
                        {
                            "requirement": "熟练使用 Python",
                            "weight": 0.18,
                            "evidence_level": "strong",
                            "evidence": ["Python、PyTorch、机器学习、深度学习。"],
                            "reasoning": "简历明确列出 Python 技能。"
                        },
                        {
                            "requirement": "熟悉大语言模型 API 调用",
                            "weight": 0.18,
                            "evidence_level": "strong",
                            "evidence": ["使用 Python、DeepSeek API、"],
                            "reasoning": "项目经历明确提及 DeepSeek API。"
                        },
                        {
                            "requirement": "了解 RAG 技术和向量数据库",
                            "weight": 0.18,
                            "evidence_level": "strong",
                            "evidence": ["BGE Embedding 和 FAISS，"],
                            "reasoning": "项目经历包含向量检索相关技术。"
                        },
                        {
                            "requirement": "有 LangChain 或 LangGraph 使用经验",
                            "weight": 0.18,
                            "evidence_level": "partial",
                            "evidence": ["了解 LangChain 和 RAG 技术。"],
                            "reasoning": "简历只明确说明了解 LangChain。"
                        },
                        {
                            "requirement": "具备 FastAPI 后端开发能力",
                            "weight": 0.18,
                            "evidence_level": "none",
                            "evidence": [],
                            "reasoning": "简历没有 FastAPI 相关证据。"
                        }
                    ],
                    "summary": "候选人具备一定的 AI 应用开发基础。"
                }"""
            )
        )
    ]

    mock_create = Mock(return_value=mock_llm_response)

    monkeypatch.setattr(
        "backend.agent.job_match_node.client.chat.completions.create",
        mock_create,
    )

    # 4. 执行真实 LangGraph
    result = jobpilot_graph.invoke({
        "resume_text": resume_text,
        "job_description": job_description,
    })

    # 5. 验证工作流结果
    assert "error" not in result
    assert result["resume_analysis"]["candidate_name"] == "张三"
    assert len(result["retrieved_documents"]) > 0
    assert result["job_match_analysis"]

    # 确认岗位匹配 LLM 只调用一次
    assert mock_create.call_count == 1
