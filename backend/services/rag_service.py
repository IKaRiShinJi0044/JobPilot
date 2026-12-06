from backend.services.vector_store import VectorStore
from backend.services.llm_service import client

from backend.prompts.prompt_manager import get_prompt

def answer_question(
    store: VectorStore,
    question: str,
    top_k: int = 3
) -> dict:
    """检索简历内容，并使用 LLM 生成回答。"""

    if not question or not question.strip():
        raise ValueError("用户问题不能为空")

    # 1. 使用 FAISS 检索相关内容
    results = store.search(
        query=question,
        top_k=top_k
    )

    # 2. 整理检索结果
    context = "\n".join(
        [
            f"{i}. {item['text']}"
            for i, item in enumerate(results, start=1)
        ]
    )

    # 3. 构建用户 Prompt
    user_prompt = f"""
请根据下面的简历内容回答用户问题。

【检索到的简历内容】
{context}

【用户问题】
{question}

请给出具体分析，并说明依据。
"""

    # 4. 调用 DeepSeek
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
                "content": get_prompt("rag_analysis")
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        stream=False,
        extra_body={
            "thinking": {
                "type": "disabled"
            }
        }
    )

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("LLM 没有返回有效回答")

    # 5. 返回回答和检索证据
    return {
        "question": question,
        "answer": answer,
        "retrieved_documents": results
    }