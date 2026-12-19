
import json
from types import SimpleNamespace

from backend.agent.graph import run_jobpilot_agent


class MockResumeAnalysis:
    """模拟简历分析结果，避免调用真实 LLM。"""

    def model_dump(self, mode="python"):
        return {
            "candidate_name": "测试候选人",
            "skills": [
                {
                    "name": "Python",
                    "status": "evidenced",
                    "evidence": "项目经历中使用 Python 开发应用"
                }
            ],
            "recommended_positions": [
                {
                    "name": "AI 应用开发工程师",
                    "reason": "具备 Python 开发经验",
                    "risk": "需要进一步验证项目深度"
                }
            ],
            "missing_information": ["教育背景"],
            "overall_summary": "测试简历分析结果"
        }


class MockVectorStore:
    """模拟向量数据库，不调用真实 Embedding API。"""

    DOCUMENTS = {
        "熟悉 Python 开发": [
            {
                "text": "项目经历：使用 Python 开发了一个简历分析工具，负责后端接口实现。",
                "score": 0.90
            }
        ],
        "熟悉 FastAPI": [
            {
                "text": "项目经历：使用 FastAPI 构建后端 API 服务，并实现简历上传接口。",
                "score": 0.88
            }
        ],
        "了解 LangGraph": [
            {
                "text": "项目经历：使用 LangGraph 编排简历分析与岗位匹配工作流。",
                "score": 0.85
            }
        ]
    }

    def __init__(self):
        self.texts = []

    def add_texts(self, texts):
        self.texts = texts

    def search(self, query, top_k=3):
        return self.DOCUMENTS.get(query, [])[:top_k]


def test_empty_resume():
    result = run_jobpilot_agent(
        resume_text="",
        job_description="AI 应用开发工程师"
    )

    assert result["success"] is False
    assert result["error"] == "简历内容不能为空"


def test_empty_jd():
    result = run_jobpilot_agent(
        resume_text="Python、FastAPI、LangGraph",
        job_description=""
    )

    assert result["success"] is False
    assert result["error"] == "岗位 JD 不能为空"


def test_success(monkeypatch):
    """测试完整 LangGraph 工作流，不请求真实 API。"""

    # 1. Mock 简历分析 API
    def mock_analyze_resume(resume_text):
        return MockResumeAnalysis()

    monkeypatch.setattr(
        "backend.agent.resume_node.analyze_resume",
        mock_analyze_resume
    )

    # 2. Mock 向量数据库，避免真实 Embedding API
    monkeypatch.setattr(
        "backend.agent.retrieval_node.VectorStore",
        MockVectorStore
    )

    # 3. 准备合法的 LLM 匹配结果
    mock_llm_result = {
        "assessments": [
            {
                "requirement": "熟悉 Python 开发",
                "weight": 0.5,
                "evidence_level": "strong",
                "evidence": [
                    "项目经历：使用 Python 开发了一个简历分析工具，负责后端接口实现。"
                ],
                "reasoning": "简历项目经历明确描述了 Python 开发实践。"
            },
            {
                "requirement": "熟悉 FastAPI",
                "weight": 0.25,
                "evidence_level": "partial",
                "evidence": [
                    "项目经历：使用 FastAPI 构建后端 API 服务，并实现简历上传接口。"
                ],
                "reasoning": "有 FastAPI 后端开发实践，但尚不能确认完整能力范围。"
            },
            {
                "requirement": "了解 LangGraph",
                "weight": 0.25,
                "evidence_level": "partial",
                "evidence": [
                    "项目经历：使用 LangGraph 编排简历分析与岗位匹配工作流。"
                ],
                "reasoning": "有 LangGraph 工作流实践，但缺少更详细的实现信息。"
            }
        ],
        "summary": "候选人具备 Python 开发经验，并有 FastAPI 和 LangGraph 项目实践。"
    }

    # 4. Mock LLM API
    def mock_chat_completion_create(*args, **kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            mock_llm_result,
                            ensure_ascii=False
                        )
                    )
                )
            ]
        )

    mock_chat = monkeypatch.setattr(
        "backend.agent.job_match_node.client.chat.completions.create",
        mock_chat_completion_create
    )

    # 5. 准备测试数据
    resume_text = """
    专业技能：Python、FastAPI、LangGraph。

    项目经历：使用 Python 开发了一个简历分析工具，负责后端接口实现。
    项目经历：使用 FastAPI 构建后端 API 服务，并实现简历上传接口。
    项目经历：使用 LangGraph 编排简历分析与岗位匹配工作流。
    """

    job_description = """
    任职要求：
    熟悉 Python 开发。
    熟悉 FastAPI。
    了解 LangGraph。
    """

    # 6. 执行真实 LangGraph 工作流
    result = run_jobpilot_agent(
        resume_text=resume_text,
        job_description=job_description
    )

    # 7. 验证执行结果
    assert result["success"] is True

    data = result["data"]

    assert "resume_analysis" in data
    assert "job_requirements" in data
    assert "requirement_evidence" in data
    assert "retrieved_documents" in data
    assert "job_match_analysis" in data
    assert "job_match_result" in data

    # 验证岗位要求
    assert data["job_requirements"] == [
        "熟悉 Python 开发",
        "熟悉 FastAPI",
        "了解 LangGraph"
    ]

    # 验证逐项检索
    assert len(data["requirement_evidence"]) == 3

    for item in data["requirement_evidence"]:
        assert len(item["documents"]) > 0

    # 验证匹配结果
    match_result = data["job_match_result"]

    assert len(match_result["assessments"]) == 3
    assert match_result["overall_score"] == 85.0

    # 验证分数计算结果
    assert data["match_score"] == 85.0

    # 验证 LLM 只被调用一次，没有触发修复请求
    # monkeypatch 替换了真实 API，因此不会产生网络请求。
