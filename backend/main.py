from fastapi import FastAPI

app = FastAPI(
    title="JobPilot AI",
    description="AI智能求职助手后端服务",
    version="0.1.0"
)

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

from pydantic import BaseModel


class JobRequest(BaseModel):
    job_title: str
    job_description: str


@app.post("/job/analyze")
def analyze_job(request: JobRequest):
    return {
        "job_title": request.job_title,
        "description_length": len(request.job_description),
        "message": "JD received successfully"
    }
#############上传接口注册路由################
from backend.api.resume import router as resume_router

app.include_router(resume_router)

#######################初始化数据库#####################
from backend.services.database import init_db

@app.on_event("startup")
def startup_event():
    init_db()