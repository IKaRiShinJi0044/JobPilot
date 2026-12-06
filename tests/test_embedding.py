from backend.services.embedding_service import (
    get_embedding,
    calculate_similarity
)

resume_text = """
熟悉 Python，具备机器学习基础，
有基于大语言模型的智能问答系统开发经验。
"""

jd_text = """
岗位要求具备 Python 开发能力，
有大语言模型应用开发经验。
"""

unrelated_text = """
岗位要求熟悉财务管理、会计核算，
具备财务报表编制经验。
"""

# 测试向量生成
vector = get_embedding(resume_text)

print("===== Embedding 测试 =====")
print("向量维度：", vector.shape)
print("向量前 10 个数：", vector[:10])

# 测试语义相似度
similarity1 = calculate_similarity(
    resume_text,
    jd_text
)

similarity2 = calculate_similarity(
    resume_text,
    unrelated_text
)

print("\n===== 相似度测试 =====")
print("简历与相关 JD：", similarity1)
print("简历与无关 JD：", similarity2)