from typing import TypedDict

class JobPilotState(TypedDict, total=False):
    """JobPilot AI Agent 工作流状态"""

    # 用户输入
    resume_text: str
    job_description: str

    # 简历分析结果
    resume_analysis: dict

    # 简历切分结果
    resume_chunks: list[str]

    # 向量检索结果
    retrieved_documents: list[dict]

    # 岗位匹配分析
    job_match_analysis: str

    # 岗位匹配结构化结果
    job_match_result: dict

    # 岗位匹配度评分
    match_score: float

    # 最终输出
    final_result: dict

    # 错误信息
    error: str

    #从 JD 提取出的岗位要求
    job_requirements: list[str]

    #每项岗位要求对应的简历证据
    requirement_evidence: list[dict]