from backend.services.llm_service import analyze_resume, client
from backend.services.vector_store import VectorStore
from backend.prompts.prompt_manager import get_prompt

def split_resume_text(
    resume_text: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[str]:
    """将简历文本切分成多个片段。"""

    if not resume_text or not resume_text.strip():
        raise ValueError("简历内容不能为空")

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("文本切分参数不合法")

    paragraphs = [
        p.strip()
        for p in resume_text.splitlines()
        if p.strip()
    ]

    chunks = []

    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            chunks.append(paragraph)
            continue

        start = 0

        while start < len(paragraph):
            end = start + chunk_size
            chunk = paragraph[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= len(paragraph):
                break

            start = end - overlap

    return chunks

def run_job_analysis(
    resume_text: str,
    job_description: str,
    top_k: int = 3
) -> dict:
    """JobPilot AI 统一业务入口。"""

    if not resume_text or not resume_text.strip():
        raise ValueError("简历内容不能为空")

    if not job_description or not job_description.strip():
        raise ValueError("岗位 JD 不能为空")

    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    # 第一步：结构化分析简历
    resume_analysis = analyze_resume(resume_text)

    # 第二步：切分简历
    resume_chunks = split_resume_text(resume_text)

    if not resume_chunks:
        raise ValueError("没有提取到有效的简历文本片段")

    # 第三步：建立 FAISS 索引
    vector_store = VectorStore()
    vector_store.add_texts(resume_chunks)

    # 第四步：根据 JD 检索相关简历证据
    retrieved_documents = vector_store.search(
        query=job_description,
        top_k=top_k
    )

    if not retrieved_documents:
        raise ValueError("没有检索到相关简历内容")

    # 第五步：整理检索到的简历证据
    context = "\n".join(
        [
            f"{i}. {item['text']}"
            for i, item in enumerate(retrieved_documents, start=1)
        ]
    )

    # 第六步：构建岗位匹配 Prompt
    user_prompt = f"""
请根据候选人的简历证据，分析其与目标岗位的匹配情况。

【目标岗位 JD】
{job_description}

【检索到的简历证据】
{context}

请严格依据以上信息进行分析。
对于没有简历证据支持的能力，必须明确标记为无法确认。
"""

    # 第七步：调用 DeepSeek，使用专门的岗位匹配 Prompt
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
                "content": get_prompt("job_match")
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

    job_match_analysis = response.choices[0].message.content

    if not job_match_analysis:
        raise ValueError("AI 没有返回有效的岗位匹配分析")

    # 第八步：统一返回结果
    return {
        "resume_analysis": resume_analysis.model_dump(mode="json"),
        "job_description": job_description,
        "retrieved_documents": retrieved_documents,
        "job_match_analysis": job_match_analysis
    }