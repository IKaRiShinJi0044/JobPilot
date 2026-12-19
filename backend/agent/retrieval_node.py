import re

from backend.agent.state import JobPilotState
from backend.services.jobpilot_service import split_resume_text
from backend.services.vector_store import VectorStore
from backend.services.relevance_filter import filter_relevant_documents


def extract_job_requirements(job_description: str) -> list[str]:
    """
    从岗位 JD 中提取独立岗位要求。

    支持：
    1. 按换行拆分要求。
    2. 按常见中文标点拆分连续要求。
    3. 拆分包含多个技术要求的复合句。
    4. 跳过岗位名称和章节标题。
    5. 去重并保留原始顺序。
    """
    if not isinstance(job_description, str) or not job_description.strip():
        return []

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

    requirements = []

    for line in job_description.splitlines():
        line = line.strip()

        if not line:
            continue

        # 去除常见列表符号
        line = re.sub(r"^[\s\-*•·\d.、）)]+", "", line).strip()

        # 去掉行首的章节标题，但保留标题后面的实际内容
        line = re.sub(
            r"^(岗位职责|职位描述|工作职责|工作内容|任职要求|任职资格|岗位要求|职位要求)"
            r"\s*[：:]\s*",
            "",
            line
        ).strip()

        if not line:
            continue

        # 跳过纯章节标题
        if any(
            line.rstrip("：:").strip() == keyword
            for keyword in title_keywords
        ):
            continue

        # 跳过短标题
        if line.endswith(("：", ":")) and len(line) < 30:
            continue

        # 按分号、句号等明显分隔符拆分
        segments = re.split(r"[；;。！？!?]+", line)

        for segment in segments:
            segment = segment.strip(" ，,、：: ")

            if len(segment) < 2:
                continue

            # 拆分常见的并列技术要求
            parts = re.split(r"[，,、]", segment)

            for part in parts:
                part = part.strip(" ：: ")

                # 清理拆分后残留的章节前缀
                part = re.sub(
                    r"^(岗位职责|职位描述|工作职责|工作内容|任职要求|任职资格|岗位要求|职位要求)"
                    r"\s*[：:]\s*",
                    "",
                    part
                ).strip()

                if len(part) < 2:
                    continue

                # 跳过独立的标题关键词
                if any(
                    part.rstrip("：:").strip() == keyword
                    for keyword in title_keywords
                ):
                    continue

                requirements.append(part)

    # 去重，保留顺序
    requirements = list(dict.fromkeys(requirements))

    # 兜底：没有成功提取时保留原始 JD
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
    5. 根据相似度过滤低质量结果
    6. 使用相关性过滤器过滤明显无关的证据
    7. 汇总检索证据
    """

    resume_text = state.get("resume_text", "")
    job_description = state.get("job_description", "")

    if not isinstance(resume_text, str) or not resume_text.strip():
        return {"error": "简历内容不能为空"}

    if not isinstance(job_description, str) or not job_description.strip():
        return {"error": "岗位 JD 不能为空"}

    try:
        # 第一步：切分简历
        resume_chunks = split_resume_text(resume_text)

        # 过滤过短文本片段
        resume_chunks = [
            chunk.strip()
            for chunk in resume_chunks
            if isinstance(chunk, str) and len(chunk.strip()) >= 10
        ]

        # 去除重复片段
        resume_chunks = list(dict.fromkeys(resume_chunks))

        if not resume_chunks:
            return {"error": "没有提取到有效的简历文本片段"}

        # 第二步：建立向量索引
        vector_store = VectorStore()
        vector_store.add_texts(resume_chunks)

        # 第三步：提取岗位要求
        job_requirements = extract_job_requirements(job_description)

        if not job_requirements:
            return {"error": "没有提取到有效的岗位要求"}

        # 第四步：逐项检索
        requirement_evidence = []

        for requirement in job_requirements:

            # FAISS 向量检索，每项岗位要求独立检索
            documents = vector_store.search(
                query=requirement,
                top_k=3
            )

            # 第一层过滤：相似度阈值
            documents = [
                document
                for document in documents
                if document["score"] >= 0.50
            ]

            # 第二层过滤：语义相关性过滤
            documents = filter_relevant_documents(
                requirement=requirement,
                documents=documents
            )

            requirement_evidence.append({
                "requirement": requirement,
                "documents": documents
            })

        # 第五步：汇总检索证据，并保留对应岗位要求
        all_documents = []

        for item in requirement_evidence:
            for document in item["documents"]:
                all_documents.append({
                    **document,
                    "matched_requirement": item["requirement"]
                })

        # 第六步：打印分项检索结果
        print("\n===== JD 分项检索结果 =====")

        for item in requirement_evidence:
            print(f"\n岗位要求：{item['requirement']}")

            if not item["documents"]:
                print("未检索到有效证据")

            for document in item["documents"]:
                print("证据：", document["text"])
                print("相似度：", document["score"])

        print("\n===== 分项检索结束 =====")

        # 第七步：返回检索结果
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