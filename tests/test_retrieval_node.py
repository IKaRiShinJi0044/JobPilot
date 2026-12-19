
from backend.agent.retrieval_node import extract_job_requirements


def test_split_compound_requirements():
    jd = "熟悉Python，掌握大模型API，了解RAG和向量数据库。"

    result = extract_job_requirements(jd)

    assert result == [
        "熟悉Python",
        "掌握大模型API",
        "了解RAG和向量数据库"
    ]


def test_split_multiline_requirements():
    jd = """
    岗位要求：
    1. 熟悉Python。
    2. 掌握FastAPI；
    3. 了解RAG和FAISS。
    """

    result = extract_job_requirements(jd)

    assert "熟悉Python" in result
    assert "掌握FastAPI" in result
    assert "了解RAG和FAISS" in result


def test_empty_jd():
    assert extract_job_requirements("") == []
    assert extract_job_requirements("   ") == []


def test_duplicate_requirements():
    jd = "熟悉Python。\n熟悉Python。"

    result = extract_job_requirements(jd)

    assert result == ["熟悉Python"]


def test_skip_section_titles():
    jd = """
    岗位职责：
    任职要求：
    熟悉Python。
    """

    result = extract_job_requirements(jd)

    assert result == ["熟悉Python"]

def test_remove_section_prefix_but_keep_content():
    jd = """
    岗位职责：负责基于大语言模型的 AI 应用开发
    任职要求：熟悉Python
    """

    result = extract_job_requirements(jd)

    assert "负责基于大语言模型的 AI 应用开发" in result
    assert "熟悉Python" in result
    assert "岗位职责：负责基于大语言模型的 AI 应用开发" not in result
    assert "任职要求：熟悉Python" not in result


from backend.agent.retrieval_node import retrieval_node


def test_retrieval_documents_preserve_requirement_mapping(monkeypatch):
    class MockVectorStore:
        def add_texts(self, texts):
            pass

        def search(self, query, top_k):
            return [{
                "text": "Python FastAPI LangGraph",
                "score": 0.8,
                "index": 0
            }]

    monkeypatch.setattr(
        "backend.agent.retrieval_node.VectorStore",
        MockVectorStore
    )

    monkeypatch.setattr(
        "backend.agent.retrieval_node.split_resume_text",
        lambda text: ["Python FastAPI LangGraph 项目经验描述"]
    )

    result = retrieval_node({
        "resume_text": "Python FastAPI LangGraph 项目经验描述",
        "job_description": "熟悉Python，掌握FastAPI，熟悉LangGraph"
    })

    assert "error" not in result
    assert len(result["requirement_evidence"]) == 3
    assert len(result["retrieved_documents"]) == 3

    matched_requirements = [
        item["matched_requirement"]
        for item in result["retrieved_documents"]
    ]

    assert matched_requirements == [
        "熟悉Python",
        "掌握FastAPI",
        "熟悉LangGraph"
    ]

def test_remove_section_prefix_after_sentence_split():
    jd = (
        "岗位职责：负责基于大语言模型的 AI 应用开发。"
        "任职要求：熟悉Python，掌握FastAPI。"
    )

    result = extract_job_requirements(jd)

    assert "负责基于大语言模型的 AI 应用开发" in result
    assert "熟悉Python" in result
    assert "掌握FastAPI" in result

    assert not any(
        item.startswith(("岗位职责：", "任职要求："))
        for item in result
    )