
import re
from typing import Any


# ============================================================
# 1. 关键词规则配置
# ============================================================

EXACT_SKILLS = {
    "fastapi": {
        "exact_terms": ["fastapi"],
        "aliases": [],
        "related_terms": [
            "python web 框架",
            "python 后端框架",
            "python 开发后端",
            "后端业务服务",
            "后端服务开发",
        ],
        "negative_terms": [
            "deepseek api",
            "openai api",
        ],
    },
    "langgraph": {
        "exact_terms": ["langgraph"],
        "aliases": ["lang graph"],
        "related_terms": [
            "agent 工作流",
            "agent 编排",
        ],
        "negative_terms": [
            "pytorch",
            "opencv",
        ],
    },
    "prompt_engineering": {
        "exact_terms": ["prompt engineering"],
        "aliases": [
            "提示词工程",
            "提示词设计",
            "prompt 优化",
            "prompt 设计",
            "大语言模型提示词",
            "提示词",
        ],
        "related_terms": [
            "提示词调试",
            "提示词迭代",
            "提示词优化",
        ],
        "negative_terms": [
            "现场部署",
            "设备安装",
        ],
    },
}


SKILL_FAMILIES = {
    "rag": {
        "exact_terms": ["rag"],
        "aliases": [
            "检索增强生成",
            "retrieval augmented generation",
            "retrieval-augmented generation",
        ],
        "related_terms": [
            "向量检索",
            "知识库检索",
            "embedding",
            "faiss",
            "向量数据库",
            "语义检索",
            "文档召回",
            "langgraph",
            "agent 工作流",
        ],
        "negative_terms": [
            "rnn",
            "lstm",
            "gru",
        ],
    },
    "vector_retrieval": {
        "exact_terms": [
            "向量检索",
            "向量数据库",
        ],
        "aliases": [
            "语义检索",
            "向量索引",
        ],
        "related_terms": [
            "embedding",
            "faiss",
            "chroma",
            "milvus",
            "相似度搜索",
            "文本召回",
        ],
        "negative_terms": [],
    },
}


CAPABILITY_TERMS = {
    "ai_project": [
        "ai 应用",
        "人工智能应用",
        "项目开发",
        "需求分析",
        "后端开发",
        "系统部署",
        "项目测试",
        "完整项目",
    ],
}


GENERAL_TERMS = {
    "python": [
        "python",
        "python 开发",
    ],
    "machine_learning": [
        "机器学习",
        "machine learning",
        "深度学习",
        "deep learning",
    ],
}


# ============================================================
# 2. 文本预处理
# ============================================================

def normalize_text(text: str) -> str:
    """统一文本格式，便于关键词匹配。"""
    text = text.casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# 3. 岗位要求分类
# ============================================================

def classify_requirement(requirement: str) -> str:
    """识别岗位要求类型。"""
    normalized = normalize_text(requirement)

    for skill in EXACT_SKILLS:
        if skill.replace("_", " ") in normalized:
            return "exact_skill"

    if any(
        term in normalized
        for term in [
            "rag",
            "检索增强生成",
            "向量数据库",
            "向量检索",
        ]
    ):
        return "skill_family"

    if any(
        term in normalized
        for term in [
            "项目经验",
            "项目开发经验",
            "完整项目",
        ]
    ):
        return "capability"

    return "general"


def identify_requirement_key(requirement: str) -> str | None:
    """根据岗位要求识别对应的规则配置。"""
    normalized = normalize_text(requirement)

    for key, config in EXACT_SKILLS.items():
        terms = config["exact_terms"] + config["aliases"]

        if any(
            normalize_text(term) in normalized
            for term in terms
        ):
            return key

    for key, config in SKILL_FAMILIES.items():
        terms = config["exact_terms"] + config["aliases"]

        if any(
            normalize_text(term) in normalized
            for term in terms
        ):
            return key

    if any(
        term in normalized
        for term in [
            "完整 ai 应用项目",
            "完整人工智能应用项目",
        ]
    ):
        return "ai_project"

    for key, terms in GENERAL_TERMS.items():
        if any(
            normalize_text(term) in normalized
            for term in terms
        ):
            return key

    return None


# ============================================================
# 4. 特殊替代技能判断
# ============================================================

def match_alternative_skills(
    requirement: str,
    document_text: str,
) -> bool:
    """
    处理明确的二选一技能要求。

    例如：
    LangChain 或 LangGraph
    LangChain / LangGraph
    LangChain、LangGraph 任意一种

    只有岗位要求明确包含两种技术时，
    才允许其中任意一种命中。
    """

    normalized_requirement = normalize_text(requirement)
    normalized_document = normalize_text(document_text)

    alternatives = [
        ("langchain", "langgraph"),
    ]

    for skill_a, skill_b in alternatives:

        # 岗位要求必须同时提及两种技能
        if (
            skill_a not in normalized_requirement
            or skill_b not in normalized_requirement
        ):
            continue

        # 文档命中任意一种即可
        if (
            skill_a in normalized_document
            or skill_b in normalized_document
        ):
            return True

    return False


# ============================================================
# 5. 关键词匹配
# ============================================================

def match_requirement_terms(
    requirement: str,
    document_text: str,
) -> dict[str, Any]:
    """检查文档是否命中岗位要求相关关键词。"""

    normalized_document = normalize_text(document_text)
    key = identify_requirement_key(requirement)

    # 特殊处理：明确的二选一技能要求
    alternative_match = match_alternative_skills(
        requirement=requirement,
        document_text=document_text,
    )

    if key is None:
        return {
            "exact_match": alternative_match,
            "related_match": False,
            "negative_match": False,
        }

    if key in EXACT_SKILLS:
        config = EXACT_SKILLS[key]

    elif key in SKILL_FAMILIES:
        config = SKILL_FAMILIES[key]

    elif key == "ai_project":
        terms = CAPABILITY_TERMS["ai_project"]

        return {
            "exact_match": False,
            "related_match": any(
                normalize_text(term) in normalized_document
                for term in terms
            ),
            "negative_match": False,
        }

    else:
        terms = GENERAL_TERMS[key]

        return {
            "exact_match": any(
                normalize_text(term) in normalized_document
                for term in terms
            ),
            "related_match": False,
            "negative_match": False,
        }

    exact_terms = (
        config["exact_terms"] + config["aliases"]
    )

    exact_match = any(
        normalize_text(term) in normalized_document
        for term in exact_terms
    )

    # 二选一技能匹配也视为有效命中
    exact_match = exact_match or alternative_match

    related_match = any(
        normalize_text(term) in normalized_document
        for term in config["related_terms"]
    )

    negative_match = any(
        normalize_text(term) in normalized_document
        for term in config["negative_terms"]
    )

    return {
        "exact_match": exact_match,
        "related_match": related_match,
        "negative_match": negative_match,
    }


# ============================================================
# 6. 明显无关内容判断
# ============================================================

def is_obviously_irrelevant(
    requirement: str,
    document_text: str,
    match_result: dict[str, Any],
) -> bool:
    """判断是否存在明显无关情况。"""

    if (
        match_result["exact_match"]
        or match_result["related_match"]
    ):
        return False

    key = identify_requirement_key(requirement)

    # 精确技能要求：没有相关技术证据时过滤
    if key in EXACT_SKILLS:
        return True

    # 技能族要求：没有相关技术信号时过滤
    if key in SKILL_FAMILIES:
        return True

    return False


# ============================================================
# 7. 主过滤函数
# ============================================================

def filter_relevant_documents(
    requirement: str,
    documents: list[dict],
) -> list[dict]:
    """
    根据岗位要求过滤明显无关的简历文档。

    保留原始文档结构，不修改 text、score、index。
    """

    if (
        not isinstance(requirement, str)
        or not requirement.strip()
    ):
        return []

    if not isinstance(documents, list):
        return []

    filtered_documents = []

    for document in documents:

        if not isinstance(document, dict):
            continue

        text = document.get("text")
        score = document.get("score")

        if (
            not isinstance(text, str)
            or not text.strip()
        ):
            continue

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
        ):
            continue

        match_result = match_requirement_terms(
            requirement=requirement,
            document_text=text,
        )

        if is_obviously_irrelevant(
            requirement=requirement,
            document_text=text,
            match_result=match_result,
        ):
            continue

        # 保留通过过滤的原始文档
        filtered_documents.append(document)

    return filtered_documents
