from langgraph.graph import StateGraph, START, END

from backend.agent.state import JobPilotState
from backend.agent.resume_node import resume_analysis_node
from backend.agent.retrieval_node import retrieval_node
from backend.agent.job_match_node import job_match_node


def check_error(state: JobPilotState) -> str:
    """检查当前工作流是否出现错误。"""

    if state.get("error"):
        return "failed"

    return "continue"


def build_jobpilot_graph():

    builder = StateGraph(JobPilotState)

    # 注册节点
    builder.add_node("resume_analysis", resume_analysis_node)
    builder.add_node("retrieval", retrieval_node)
    builder.add_node("job_match", job_match_node)

    # 设置入口
    builder.add_edge(START, "resume_analysis")

    # 简历分析后的条件路由
    builder.add_conditional_edges(
        "resume_analysis",
        check_error,
        {
            "continue": "retrieval",
            "failed": END
        }
    )

    # 检索后的条件路由
    builder.add_conditional_edges(
        "retrieval",
        check_error,
        {
            "continue": "job_match",
            "failed": END
        }
    )

    # 岗位匹配后结束
    builder.add_edge("job_match", END)

    return builder.compile()

jobpilot_graph = build_jobpilot_graph()

def run_jobpilot_agent(
    resume_text: str,
    job_description: str
) -> dict:
    """
    JobPilot AI Agent 统一执行入口。
    """

    # 输入校验
    if not resume_text or not resume_text.strip():
        return {
            "success": False,
            "data": None,
            "error": "简历内容不能为空"
        }

    if not job_description or not job_description.strip():
        return {
            "success": False,
            "data": None,
            "error": "岗位 JD 不能为空"
        }

    try:
        # 初始化工作流状态
        initial_state = {
            "resume_text": resume_text,
            "job_description": job_description
        }

        # 执行 LangGraph
        result = jobpilot_graph.invoke(initial_state)

        # 检查工作流错误
        if result.get("error"):
            return {
                "success": False,
                "data": None,
                "error": result["error"]
            }

        # 统一返回结果

        return {
            "success": True,
            "data": {
                # 简历分析
                "resume_analysis": result.get("resume_analysis"),

                # JD 分项检索
                "job_requirements": result.get("job_requirements", []),
                "requirement_evidence": result.get("requirement_evidence", []),
                "retrieved_documents": result.get("retrieved_documents", []),

                # 岗位匹配分析
                "job_match_analysis": result.get("job_match_analysis"),

                # 结构化评分结果
                "job_match_result": result.get("job_match_result"),
                "match_score": result.get("match_score")
            },
            "error": None
        }


    except Exception as e:
        return {
            "success": False,
            "data": None,
            "error": f"Agent 执行失败：{str(e)}"
        }
