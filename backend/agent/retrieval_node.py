from backend.agent.state import JobPilotState
from backend.services.jobpilot_service import split_resume_text
from backend.services.vector_store import VectorStore


def extract_job_requirements(job_description: str) -> list[str]:
    """
    从岗位 JD 中提取有效的岗位要求。
    当前采用规则提取，跳过岗位名称和章节标题。
    """

    if not job_description or not job_description.strip():
        return []

    requirements = []

    # 可能只是章节标题或岗位名称的关键词
    title_keywords = [
        "岗位职责",
        "职位描述",
        "任职要求",
        "任职资格",
        "岗位要求",
        "职位要求",
        "工作职责",
        "岗位名称",
        "职位名称",
        "招聘岗位",
        "工作内容",
        "公司介绍",
        "薪资待遇",
        "福利待遇",
    ]

    for line in job_description.splitlines():
        line = line.strip()

        if not line:
            continue

        # 去除常见列表符号
        line = line.lstrip("-*•0123456789.、）) ")

        line = line.strip()

        if len(line) < 2:
            continue

        # 跳过纯标题
        if any(keyword in line for keyword in title_keywords):
            continue

        # 跳过以冒号结尾的短标题
        if line.endswith(("：", ":")) and len(line) < 30:
            continue

        requirements.append(line)

    # 去除重复要求，保留原有顺序
    requirements = list(dict.fromkeys(requirements))

    # 如果没有换行，整段 JD 作为一个要求
    if not requirements:
        requirements = [job_description.strip()]

    return requirements

def retrieval_node(state: JobPilotState) -> dict:
    """
    简历检索节点：
    1. 切分简历
    2. 建立 FAISS 向量索引
    3. 提取岗位要求
    4. 针对每项岗位要求独立检索
    """

    resume_text = state.get("resume_text", "")
    job_description = state.get("job_description", "")

    if not resume_text.strip():
        return {"error": "简历内容不能为空"}

    if not job_description.strip():
        return {"error": "岗位 JD 不能为空"}

    try:
        # 第一步：切分简历
        resume_chunks = split_resume_text(resume_text)

        # 过滤过短的文本片段
        resume_chunks = [
            chunk for chunk in resume_chunks
            if len(chunk.strip()) >= 10
        ]

        # 去除完全重复的文本片段
        resume_chunks = list(dict.fromkeys(resume_chunks))

        if not resume_chunks:
            return {"error": "没有提取到有效的简历文本片段"}

        # 第二步：建立向量索引
        vector_store = VectorStore()
        vector_store.add_texts(resume_chunks)

        # 第三步：提取岗位要求
        job_requirements = extract_job_requirements(job_description)

        # 第四步：逐项检索
        requirement_evidence = []

        for requirement in job_requirements:
            documents = vector_store.search(
                query=requirement,
                top_k=3
            )

            # 过滤相似度较低的检索结果
            documents = [
                document
                for document in documents
                if document["score"] >= 0.50
            ]

            requirement_evidence.append({
                "requirement": requirement,
                "documents": documents
            })

        # 第五步：汇总去重后的检索证据
        all_documents = []
        seen_texts = set()

        for item in requirement_evidence:
            for document in item["documents"]:
                text = document["text"]

                if text not in seen_texts:
                    seen_texts.add(text)
                    all_documents.append(document)

        if not all_documents:
            return {"error": "没有检索到相关简历内容"}

        print("\n===== JD 分项检索结果 =====")

        for item in requirement_evidence:
            print(f"\n岗位要求：{item['requirement']}")

            for document in item["documents"]:
                print("证据：", document["text"])
                print("相似度：", document["score"])

        print("\n===== 分项检索结束 =====")

        return {
            "resume_chunks": resume_chunks,
            "job_requirements": job_requirements,
            "requirement_evidence": requirement_evidence,
            "retrieved_documents": all_documents
        }

    except Exception as e:
        return {
            "error": f"简历检索失败：{str(e)}"
        }