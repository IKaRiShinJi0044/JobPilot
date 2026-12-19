
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.agent.graph import run_jobpilot_agent
from backend.api.resume import router as resume_router
from backend.services.database import init_db, get_resume


app = FastAPI(
    title="JobPilot AI",
    description="AI智能求职助手后端服务",
    version="0.1.0"
)


class JobRequest(BaseModel):
    resume_id: int = Field(gt=0, description="已上传简历的 ID")
    job_title: str = Field(min_length=1, description="岗位名称")
    job_description: str = Field(min_length=1, description="岗位 JD")


@app.get("/")
def root():
    return {
        "message": "Welcome to JobPilot AI"
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "JobPilot AI"
    }


@app.post("/job/analyze")
def analyze_job(request: JobRequest):
    # 1. 查询已上传的简历
    resume = get_resume(request.resume_id)

    if resume is None:
        raise HTTPException(
            status_code=404,
            detail="简历不存在，请先上传简历"
        )

    # 2. 获取 PDF 提取的简历文本
    resume_text = resume.get("extracted_text", "")

    if not isinstance(resume_text, str) or not resume_text.strip():
        raise HTTPException(
            status_code=400,
            detail="简历内容为空，无法进行岗位分析"
        )

    # 3. 调用 LangGraph Agent
    result = run_jobpilot_agent(
        resume_text=resume_text,
        job_description=request.job_description
    )

    # 4. 处理 Agent 执行失败
    if not result.get("success"):
        raise HTTPException(
            status_code=500,
            detail=result.get("error", "岗位分析失败")
        )

    # 5. 返回分析结果
    return {
        "success": True,
        "resume_id": request.resume_id,
        "filename": resume.get("filename"),
        "job_title": request.job_title,
        "data": result["data"]
    }


# 注册简历上传路由
app.include_router(resume_router)


# 初始化数据库
@app.on_event("startup")
def startup_event():
    init_db()
