from backend.agent.state import JobPilotState
from backend.services.llm_service import analyze_resume

def resume_analysis_node(state: JobPilotState) -> dict:
    """
    简历分析节点：
    调用现有 LLM 服务，完成简历结构化分析。
    """

    resume_text = state.get("resume_text", "")

    if not resume_text.strip():
        return {
            "error": "简历内容不能为空"
        }

    try:
        # 调用已经完成的简历分析服务
        resume_analysis = analyze_resume(resume_text)

        return {
            "resume_analysis": resume_analysis.model_dump(mode="json")
        }

    except Exception as e:
        return {
            "error": f"简历分析失败：{str(e)}"
        }