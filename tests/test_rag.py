from backend.services.vector_store import VectorStore
from backend.services.rag_service import answer_question

# 模拟简历中的项目经历
resume_chunks = [
    "使用 Python 和 LangChain 开发大语言模型智能问答系统，实现文档检索和问答。",
    "使用 PyTorch 构建图像分类模型，完成数据预处理、模型训练和准确率评估。",
    "使用 FastAPI 开发后端接口，实现用户注册、登录和数据库数据管理。",
    "使用 Pandas 和 NumPy 进行数据分析和数据处理。",
    "熟悉 Git，能够进行代码版本管理和团队协作。"
]

# 创建 FAISS 索引
store = VectorStore()
store.add_texts(resume_chunks)

# 用户提出问题
questions = [
    "候选人有哪些深度学习和模型训练经验？",
    "候选人有哪些 Python 后端开发经验？"
]

for question in questions:
    print("\n" + "=" * 50)
    print("问题：", question)

    result = answer_question(
        store=store,
        question=question,
        top_k=3
    )

    print("\n检索结果：")
    for item in result["retrieved_documents"]:
        print(
            f"相似度：{item['score']:.4f}",
            item["text"]
        )

    print("\nAI 分析：")
    print(result["answer"])

# 执行 RAG
result = answer_question(
    store=store,
    question=question,
    top_k=3
)

print("===== RAG 测试 =====")

print("\n用户问题：")
print(result["question"])

print("\n===== 检索到的简历内容 =====")

for item in result["retrieved_documents"]:
    print("-", item["text"])
    print("相似度：", round(item["score"], 4))

print("\n===== DeepSeek 分析结果 =====")
print(result["answer"])