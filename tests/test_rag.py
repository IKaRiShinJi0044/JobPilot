
from unittest.mock import Mock

from backend.services.vector_store import VectorStore
from backend.services.rag_service import answer_question


def test_rag_with_mock_llm(monkeypatch):
    """测试真实向量检索与 Mock LLM 生成回答。"""

    resume_chunks = [
        "使用 Python 和 LangChain 开发大语言模型智能问答系统，实现文档检索和问答。",
        "使用 PyTorch 构建图像分类模型，完成数据预处理、模型训练和准确率评估。",
        "使用 FastAPI 开发后端接口，实现用户注册、登录和数据库管理。",
        "使用 Pandas 和 NumPy 进行数据分析和数据处理。",
        "熟悉 Git，能够进行代码版本管理和团队协作。",
    ]

    store = VectorStore()
    store.add_texts(resume_chunks)

    mock_response = Mock()
    mock_response.choices = [
        Mock(
            message=Mock(
                content="候选人具有 Python 和 LangChain 项目经验，依据是简历中的相关项目描述。"
            )
        )
    ]

    mock_create = Mock(return_value=mock_response)

    monkeypatch.setattr(
        "backend.services.rag_service.client.chat.completions.create",
        mock_create,
    )

    questions = [
        "候选人有哪些深度学习和模型训练经验？",
        "候选人有哪些 Python 后端开发经验？",
    ]

    for question in questions:
        result = answer_question(
            store=store,
            question=question,
            top_k=3,
        )

        assert result["question"] == question
        assert result["answer"]
        assert len(result["retrieved_documents"]) > 0

    # 两个问题应该对应两次 Mock LLM 调用
    assert mock_create.call_count == 2


def test_rag_rejects_empty_question():
    """测试空问题校验。"""

    store = VectorStore()

    try:
        answer_question(store=store, question="")
        assert False, "应该抛出 ValueError"
    except ValueError as exc:
        assert "用户问题不能为空" in str(exc)
