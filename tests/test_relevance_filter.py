
import pytest

from backend.services.relevance_filter import filter_relevant_documents


def make_document(text: str, score: float = 0.75, index: int = 0) -> dict:
    return {
        "text": text,
        "score": score,
        "index": index,
    }


@pytest.mark.parametrize(
    "requirement, document_text, expected",
    [
        # RAG：明确相关
        (
            "具备 RAG 检索增强生成开发经验",
            "使用 BGE Embedding 和 FAISS 实现向量检索与知识库问答",
            True,
        ),
        # RAG：明显无关
        (
            "具备 RAG 检索增强生成开发经验",
            "使用 RNN、LSTM、GRU 进行深度学习模型训练",
            False,
        ),
        # RAG：间接相关
        (
            "具备 RAG 检索增强生成开发经验",
            "使用 LangGraph 编排大语言模型工作流",
            True,
        ),
        # FastAPI：明确相关
        (
            "熟悉 FastAPI 构建后端服务",
            "使用 FastAPI 构建 RESTful API 后端服务",
            True,
        ),
        # FastAPI：不能将普通 API 调用视为 FastAPI
        (
            "熟悉 FastAPI 构建后端服务",
            "调用 DeepSeek API 实现大语言模型应用",
            False,
        ),
        # FastAPI：边界情况，Python 后端开发
        (
            "熟悉 FastAPI 构建后端服务",
            "使用 Python 开发后端业务服务",
            True,
        ),
        # Prompt Engineering：明确相关
        (
            "熟悉 Prompt Engineering",
            "设计、调试和迭代优化大语言模型提示词",
            True,
        ),
        # Prompt Engineering：明显无关
        (
            "熟悉 Prompt Engineering",
            "负责现场系统部署、设备安装和调试",
            False,
        ),
        # LangGraph：明确相关
        (
            "熟悉 LangGraph 等 Agent 框架",
            "使用 LangGraph 编排 Agent 工作流",
            True,
        ),
        # LangGraph：明显无关
        (
            "熟悉 LangGraph 等 Agent 框架",
            "熟悉 PyTorch、OpenCV 和 RNN 模型训练",
            False,
        ),
        # 向量检索：语义描述，没有精确技术名称
        (
            "具备向量数据库及知识库检索开发经验",
            "使用向量索引实现文本语义匹配和相似内容召回",
            True,
        ),
        # 完整 AI 项目经验
        (
            "有完整 AI 应用项目开发经验",
            "独立完成 AI 应用需求分析、后端开发、测试和部署",
            True,
        ),
    ],
)
def test_relevance_filter_cases(requirement, document_text, expected):
    documents = [make_document(document_text)]

    result = filter_relevant_documents(requirement, documents)

    assert bool(result) is expected


def test_high_score_unrelated_document_is_filtered():
    documents = [
        make_document(
            "使用 RNN、LSTM 和 GRU 进行模型训练",
            score=0.90,
        )
    ]

    result = filter_relevant_documents(
        "具备 RAG 检索增强生成开发经验",
        documents,
    )

    assert result == []


def test_relevant_document_is_preserved():
    document = make_document(
        "使用 FastAPI 构建 RESTful API 服务",
        score=0.78,
        index=5,
    )

    result = filter_relevant_documents(
        "熟悉 FastAPI 构建后端服务",
        [document],
    )

    assert result == [document]


def test_multiple_documents_are_filtered_independently():
    relevant = make_document(
        "使用 LangGraph 编排 Agent 工作流",
        index=0,
    )
    irrelevant = make_document(
        "使用 OpenCV 进行图像处理",
        index=1,
    )

    result = filter_relevant_documents(
        "熟悉 LangGraph 等 Agent 框架",
        [relevant, irrelevant],
    )

    assert result == [relevant]


def test_empty_documents():
    result = filter_relevant_documents(
        "熟悉 FastAPI",
        [],
    )

    assert result == []


def test_same_document_can_be_reused_for_different_requirements():
    document = make_document(
        "使用 LangGraph 编排 RAG 知识库问答工作流",
    )

    rag_result = filter_relevant_documents(
        "具备 RAG 开发经验",
        [document],
    )
    langgraph_result = filter_relevant_documents(
        "熟悉 LangGraph",
        [document],
    )

    assert rag_result == [document]
    assert langgraph_result == [document]
