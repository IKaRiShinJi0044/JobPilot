from backend.services.vector_store import VectorStore

# 1. 准备模拟简历中的项目经历
resume_chunks = [
    "使用 Python 和 LangChain 开发大语言模型智能问答系统，实现文档检索和问答。",
    "使用 PyTorch 构建图像分类模型，完成数据预处理、模型训练和准确率评估。",
    "使用 FastAPI 开发后端接口，实现用户注册、登录和数据库数据管理。",
    "熟悉 HTML、CSS 和 JavaScript，能够开发基础网页。",
    "使用 Pandas 和 NumPy 进行数据分析和数据处理。"
]

# 2. 创建向量数据库
store = VectorStore()

# 3. 将简历文本添加到 FAISS
store.add_texts(resume_chunks)

print("===== FAISS 索引测试 =====")
print("索引向量数量：", store.index.ntotal)
print("向量维度：", store.index.d)

# 4. 输入岗位 JD，检索相关经历
query = """
岗位要求：
熟悉 Python 开发，具备 FastAPI 后端开发经验，
有大语言模型应用开发项目经验。
"""

results = store.search(query, top_k=3)

print("\n===== 检索结果 =====")

for i, result in enumerate(results, start=1):
    print(f"\n第 {i} 条")
    print("相似度：", round(result["score"], 4))
    print("简历内容：", result["text"])

# 5. 保存索引
store.save("data/faiss_test")

print("\nFAISS 索引保存成功！")


# 6. 重新加载索引
loaded_store = VectorStore.load("data/faiss_test")

print("重新加载后的向量数量：", loaded_store.index.ntotal)

# 7. 再次检索
loaded_results = loaded_store.search(query, top_k=3)

print("\n===== 重新加载后的检索结果 =====")

for i, result in enumerate(loaded_results, start=1):
    print(f"{i}. {result['text']}")
    print("相似度：", round(result["score"], 4))